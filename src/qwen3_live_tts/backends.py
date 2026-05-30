from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
from huggingface_hub import snapshot_download

from .models import BackendName, default_backend
from .onnx_backend import ONNXProviderPreference, QwenOnnxPipeline, inspect_onnx_runtime, onnx_install_hint
from .profiles import VoiceProfile

VoiceMode = Literal["custom", "design", "clone"]


@dataclass(frozen=True)
class TTSRequest:
    text: str
    profile: VoiceProfile
    lang: str = "english"
    max_tokens: int = 1536
    streaming_interval: float = 0.32
    chunk_size: int = 8
    vocoder_left_context_frames: int = 12
    vocoder_right_context_frames: int = 6
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05
    context_before: str = ""
    context_after: str = ""


def _context_instruction(request: TTSRequest) -> str | None:
    if not request.context_before and not request.context_after:
        return None
    parts = [
        "This target text is one section of a longer narration. Keep the same narrator voice, pacing, "
        "energy, emotional arc, and intonation as the surrounding context. Do not read the context; "
        "read only the target text."
    ]
    if request.context_before:
        parts.append(f"Previous context, not to read: {request.context_before}")
    if request.context_after:
        parts.append(f"Upcoming context, not to read: {request.context_after}")
    return "\n".join(parts)


def _combine_instruct(base: str | None, request: TTSRequest) -> str | None:
    context = _context_instruction(request)
    if base and context:
        return f"{base}\n\n{context}"
    return base or context


def _model_supports_instruct(profile: VoiceProfile) -> bool:
    model = profile.model.resolved.lower()
    return profile.mode == "design" or "1.7b" in model or "voicedesign" in model


class QwenBackend:
    sample_rate = 24000

    def load(self, model_id: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def generate(self, request: TTSRequest) -> Iterator[tuple[np.ndarray, int]]:  # pragma: no cover - interface
        raise NotImplementedError


class MLXQwenBackend(QwenBackend):
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def load(self, model_id: str) -> None:
        if model_id in self._models:
            return
        from mlx_audio.tts.utils import load_model

        self._models[model_id] = load_model(model_id)

    def _model(self, model_id: str):
        self.load(model_id)
        return self._models[model_id]

    def generate(self, request: TTSRequest) -> Iterator[tuple[np.ndarray, int]]:
        profile = request.profile
        model = self._model(profile.model.resolved)
        kwargs = {
            "text": request.text,
            "lang_code": request.lang,
            "max_tokens": request.max_tokens,
            "verbose": False,
            "stream": True,
            "streaming_interval": request.streaming_interval,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
        }
        if profile.mode == "custom":
            kwargs["voice"] = profile.speaker
            if _model_supports_instruct(profile):
                instruct = _combine_instruct(profile.instruct, request)
                if instruct:
                    kwargs["instruct"] = instruct
        elif profile.mode == "design":
            kwargs["instruct"] = _combine_instruct(profile.instruct, request)
        elif profile.mode == "clone":
            if not profile.ref_audio:
                raise ValueError("clone voice requires ref_audio")
            kwargs["ref_audio"] = str(profile.ref_audio)
            kwargs["ref_text"] = profile.ref_text or ""
        else:
            raise ValueError(f"Unsupported voice mode: {profile.mode}")

        for result in model.generate(**kwargs):
            audio = getattr(result, "audio", None)
            if audio is None:
                continue
            chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
            if chunk.size:
                yield chunk, int(getattr(model, "sample_rate", self.sample_rate))


class FasterQwenBackend(QwenBackend):
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._models: dict[str, object] = {}

    def load(self, model_id: str) -> None:
        if model_id in self._models:
            return
        import torch
        from faster_qwen3_tts import FasterQwen3TTS

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        self._models[model_id] = FasterQwen3TTS.from_pretrained(
            model_id,
            device=self.device,
            dtype=dtype,
            attn_implementation="eager",
        )

    def _model(self, model_id: str):
        self.load(model_id)
        return self._models[model_id]

    def _language(self, lang: str) -> str:
        return "English" if lang in ("auto", "en", "english") else lang

    def generate(self, request: TTSRequest) -> Iterator[tuple[np.ndarray, int]]:
        profile = request.profile
        model = self._model(profile.model.resolved)
        language = self._language(request.lang)
        common = {
            "text": request.text,
            "language": language,
            "chunk_size": request.chunk_size,
            "max_new_tokens": request.max_tokens,
            "non_streaming_mode": True,
        }
        if profile.mode == "custom":
            gen = model.generate_custom_voice_streaming(
                **common,
                speaker=profile.speaker,
                instruct=_combine_instruct(profile.instruct, request) if _model_supports_instruct(profile) else None,
            )
        elif profile.mode == "design":
            gen = model.generate_voice_design_streaming(
                **common,
                instruct=_combine_instruct(profile.instruct, request),
            )
        elif profile.mode == "clone":
            if not profile.ref_audio:
                raise ValueError("clone voice requires ref_audio")
            gen = model.generate_voice_clone_streaming(
                **common,
                ref_audio=str(profile.ref_audio),
                ref_text=profile.ref_text or "",
                xvec_only=False,
                parity_mode=False,
            )
        else:
            raise ValueError(f"Unsupported voice mode: {profile.mode}")

        for audio, sr, _timing in gen:
            chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
            if chunk.size:
                yield chunk, int(sr)


class ONNXQwenBackend(QwenBackend):
    def __init__(self, provider: ONNXProviderPreference = "auto") -> None:
        self.provider = provider
        self.runtime = inspect_onnx_runtime(provider)
        self._pipelines: dict[str, QwenOnnxPipeline] = {}

    def _model_path(self, model_id: str) -> Path:
        path = Path(model_id).expanduser()
        if path.exists():
            return path
        return Path(snapshot_download(model_id))

    def load(self, model_id: str) -> None:
        if model_id in self._pipelines:
            return
        if not self.runtime.package_available:
            raise RuntimeError(
                f"ONNX Runtime is not installed. Install the desired provider with: {onnx_install_hint(self.provider)}"
            )
        if not self.runtime.selected_providers:
            raise RuntimeError(
                "No usable ONNX Runtime provider was found. "
                f"Available providers: {self.runtime.available_providers or 'none'}"
            )
        self._pipelines[model_id] = QwenOnnxPipeline(self._model_path(model_id), self.runtime)

    def _pipeline(self, model_id: str) -> QwenOnnxPipeline:
        self.load(model_id)
        return self._pipelines[model_id]

    def generate(self, request: TTSRequest) -> Iterator[tuple[np.ndarray, int]]:
        profile = request.profile
        pipeline = self._pipeline(profile.model.resolved)
        common = {
            "text": request.text,
            "language": request.lang,
            "max_new_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_k": request.top_k,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "emit_frames": max(1, int(request.chunk_size)),
            "left_context_frames": max(0, int(request.vocoder_left_context_frames)),
            "right_context_frames": max(0, int(request.vocoder_right_context_frames)),
        }
        if profile.mode == "custom":
            gen = pipeline.synthesize_stream(
                **common,
                speaker=profile.speaker,
                instruct=_combine_instruct(profile.instruct, request) if _model_supports_instruct(profile) else None,
            )
        elif profile.mode == "design":
            gen = pipeline.synthesize_stream(
                **common,
                speaker=profile.speaker or "ryan",
                instruct=_combine_instruct(profile.instruct, request),
            )
        elif profile.mode == "clone":
            if not profile.ref_audio:
                raise ValueError("clone voice requires ref_audio")
            gen = pipeline.synthesize_stream(
                **common,
                speaker=None,
                instruct=None,
                ref_audio=profile.ref_audio,
                ref_text=profile.ref_text,
            )
        else:
            raise ValueError(f"Unsupported voice mode: {profile.mode}")
        for audio in gen:
            chunk = np.asarray(audio, dtype=np.float32).reshape(-1)
            if chunk.size:
                yield chunk, pipeline.sample_rate


def create_backend(name: BackendName | None = None, *, onnx_provider: ONNXProviderPreference = "auto") -> QwenBackend:
    name = name or default_backend()
    if name == "mlx":
        return MLXQwenBackend()
    if name == "faster":
        return FasterQwenBackend()
    if name == "onnx":
        return ONNXQwenBackend(provider=onnx_provider)
    raise ValueError(f"Unsupported backend: {name}")

from __future__ import annotations

import platform
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download

STTBackendName = Literal["mlx", "nano"]

STT_MODEL_ALIASES: dict[str, dict[STTBackendName, str]] = {
    "parakeet-v3": {
        "mlx": "mlx-community/parakeet-tdt-0.6b-v3",
        "nano": "nvidia/parakeet-tdt-0.6b-v3",
    },
    "parakeet-v2": {
        "mlx": "mlx-community/parakeet-tdt-0.6b-v2",
        "nano": "nvidia/parakeet-tdt-0.6b-v2",
    },
}


@dataclass(frozen=True)
class STTModelSpec:
    requested: str
    resolved: str
    backend: STTBackendName


@dataclass(frozen=True)
class STTRequest:
    audio_path: Path
    model: STTModelSpec
    language: str | None = None


@dataclass(frozen=True)
class STTResult:
    text: str
    language: str | None
    audio_seconds: float
    model: STTModelSpec


def default_stt_backend() -> STTBackendName:
    return "mlx" if platform.system() == "Darwin" else "nano"


def resolve_stt_model(model: str, backend: STTBackendName | None = None) -> STTModelSpec:
    backend = backend or default_stt_backend()
    resolved = STT_MODEL_ALIASES.get(model, {}).get(backend, model)
    return STTModelSpec(requested=model, resolved=resolved, backend=backend)


def ensure_stt_model(
    model: str = "parakeet-v3", backend: STTBackendName | None = None, *, refresh: bool = False
) -> Path:
    spec = resolve_stt_model(model, backend)
    if Path(spec.resolved).exists():
        return Path(spec.resolved)
    return Path(snapshot_download(spec.resolved, force_download=refresh))


def _recording_output_path(output_path: Path | None = None) -> Path:
    path = output_path
    if path is None:
        tmp = tempfile.NamedTemporaryFile(prefix="qtts-stt-", suffix=".wav", delete=False)
        tmp.close()
        path = Path(tmp.name)
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _sounddevice_module():
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover - base dependency, but clearer error
        raise RuntimeError("sounddevice is required for microphone recording") from exc
    return sd


def record_microphone(
    seconds: float,
    output_path: Path | None = None,
    *,
    sample_rate: int = 16000,
) -> Path:
    if seconds <= 0:
        raise ValueError("record seconds must be greater than zero")
    sd = _sounddevice_module()

    frames = int(seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    path = _recording_output_path(output_path)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate)
    return path


def record_microphone_until_stop(
    output_path: Path | None = None,
    *,
    sample_rate: int = 16000,
) -> Path:
    sd = _sounddevice_module()
    chunks: list[np.ndarray] = []

    def callback(indata, _frames, _time, _status) -> None:
        chunks.append(np.asarray(indata, dtype=np.float32).copy().reshape(-1))

    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", callback=callback):
            input()
    except (EOFError, KeyboardInterrupt):
        pass

    audio = np.concatenate(chunks).astype(np.float32) if chunks else np.empty(0, dtype=np.float32)
    path = _recording_output_path(output_path)
    sf.write(str(path), audio, sample_rate)
    return path


def _resample_linear(audio: np.ndarray, source_sample_rate: int, target_sample_rate: int) -> np.ndarray:
    if source_sample_rate == target_sample_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.shape[0] / float(source_sample_rate)
    target_frames = max(1, int(round(duration * target_sample_rate)))
    source_positions = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False, dtype=np.float64)
    target_positions = np.linspace(0.0, duration, num=target_frames, endpoint=False, dtype=np.float64)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def read_audio_mono(path: Path, target_sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path.expanduser()), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    sr = int(sr)
    if sr != target_sample_rate:
        arr = _resample_linear(arr.reshape(-1), sr, target_sample_rate)
        sr = target_sample_rate
    return arr.reshape(-1), int(sr)


def _result_text(result: object) -> str:
    if hasattr(result, "text"):
        return str(getattr(result, "text") or "").strip()
    if isinstance(result, dict):
        return str(result.get("text") or "").strip()
    return str(result or "").strip()


def _result_language(result: object, fallback: str | None = None) -> str | None:
    for attr in ("language", "language_code", "lang"):
        if hasattr(result, attr):
            value = getattr(result, attr)
            if value:
                return str(value)
    if isinstance(result, dict):
        for key in ("language", "language_code", "lang"):
            if result.get(key):
                return str(result[key])
    return fallback


class ParakeetSTTBackend:
    sample_rate = 16000

    def load(self, model_id: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def transcribe(self, request: STTRequest) -> STTResult:  # pragma: no cover - interface
        raise NotImplementedError


class MLXParakeetBackend(ParakeetSTTBackend):
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def load(self, model_id: str) -> None:
        if model_id in self._models:
            return
        from mlx_audio.stt.generate import load_model

        self._models[model_id] = load_model(model_id)

    def _model(self, model_id: str):
        self.load(model_id)
        return self._models[model_id]

    def transcribe(self, request: STTRequest) -> STTResult:
        audio, sr = read_audio_mono(request.audio_path, self.sample_rate)
        model = self._model(request.model.resolved)
        try:
            import mlx.core as mx
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "mlx is required for Parakeet STT on macOS. Install with: uv sync --extra macos"
            ) from exc

        result = model.decode_chunk(mx.array(audio, dtype=mx.float32), verbose=False)
        return STTResult(
            text=_result_text(result),
            language=_result_language(result, request.language),
            audio_seconds=float(audio.shape[0] / sr) if sr else 0.0,
            model=request.model,
        )


class NanoParakeetBackend(ParakeetSTTBackend):
    def __init__(self, device: str = "auto") -> None:
        self.device = device
        self._models: dict[str, object] = {}

    def _device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self, model_id: str) -> None:
        if model_id in self._models:
            return
        try:
            from nano_parakeet import from_pretrained
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "nano-parakeet is required for Parakeet STT on Windows/CPU/CUDA. Install with: uv sync --extra stt-nano"
            ) from exc

        self._models[model_id] = from_pretrained(model_name=model_id, device=self._device())

    def _model(self, model_id: str):
        self.load(model_id)
        return self._models[model_id]

    def transcribe(self, request: STTRequest) -> STTResult:
        audio, sr = read_audio_mono(request.audio_path, self.sample_rate)
        model = self._model(request.model.resolved)
        result = model.transcribe(audio)
        return STTResult(
            text=_result_text(result),
            language=_result_language(result, request.language),
            audio_seconds=float(audio.shape[0] / sr) if sr else 0.0,
            model=request.model,
        )


def create_stt_backend(name: STTBackendName | None = None, *, device: str = "auto") -> ParakeetSTTBackend:
    name = name or default_stt_backend()
    if name == "mlx":
        return MLXParakeetBackend()
    if name == "nano":
        return NanoParakeetBackend(device=device)
    raise ValueError(f"Unsupported STT backend: {name}")

from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from huggingface_hub import snapshot_download

BackendName = Literal["mlx", "faster", "onnx"]

MODEL_ALIASES: dict[str, dict[BackendName, str]] = {
    "base-0.6b": {
        "mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-6bit",
        "faster": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "onnx": "elbruno/Qwen3-TTS-12Hz-0.6B-Base-ONNX",
    },
    "base-1.7b": {
        "mlx": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit",
        "faster": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "onnx": "elbruno/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX",
    },
    "custom-0.6b": {
        "mlx": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-6bit",
        "faster": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "onnx": "elbruno/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX",
    },
    "custom-1.7b": {
        "mlx": "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit",
        "faster": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "onnx": "elbruno/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX",
    },
    "voice-design-1.7b": {
        "mlx": "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-6bit",
        "faster": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "onnx": "elbruno/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX",
    },
}


def _torch_cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _onnx_runtime_available() -> bool:
    try:
        import onnxruntime as ort
    except Exception:
        return False
    try:
        return bool(ort.get_available_providers())
    except Exception:
        return False


def default_backend() -> BackendName:
    system = platform.system()
    if system == "Darwin":
        return "mlx"
    if system == "Windows":
        return "faster" if _torch_cuda_available() else "onnx"
    if _onnx_runtime_available():
        return "onnx"
    return "faster"


@dataclass(frozen=True)
class ModelSpec:
    requested: str
    resolved: str
    backend: BackendName


def resolve_model(model: str, backend: BackendName | None = None) -> ModelSpec:
    backend = backend or default_backend()
    resolved = MODEL_ALIASES.get(model, {}).get(backend, model)
    return ModelSpec(requested=model, resolved=resolved, backend=backend)


class ModelManager:
    def __init__(self, backend: BackendName | None = None) -> None:
        self.backend = backend or default_backend()

    def resolve(self, model: str) -> ModelSpec:
        return resolve_model(model, self.backend)

    def ensure(self, model: str, refresh: bool = False) -> Path:
        spec = self.resolve(model)
        if Path(spec.resolved).exists():
            return Path(spec.resolved)
        return Path(snapshot_download(spec.resolved, force_download=refresh))

    def ensure_for_profiles(self, profiles: dict[str, dict], refresh: bool = False) -> list[tuple[str, Path]]:
        pulled: list[tuple[str, Path]] = []
        seen: set[str] = set()
        for profile in profiles.values():
            model = str(profile.get("model", "custom-1.7b"))
            if model in seen:
                continue
            seen.add(model)
            pulled.append((model, self.ensure(model, refresh=refresh)))
        return pulled

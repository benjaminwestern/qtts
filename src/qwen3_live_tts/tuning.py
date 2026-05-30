from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .models import BackendName


@dataclass(frozen=True)
class RuntimeTuning:
    buffer_seconds: float = 1.0
    chunk_chars: int = 1600
    pause_ms: int = 220
    style_context_chars: int = 360
    lang: str = "english"
    max_tokens: int = 1536
    streaming_interval: float = 0.32
    stream_codec_frames: int = 8
    vocoder_left_context_frames: int = 12
    vocoder_right_context_frames: int = 6
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05


BACKEND_TUNING_DEFAULTS: dict[BackendName, RuntimeTuning] = {
    "mlx": RuntimeTuning(
        buffer_seconds=1.0,
        streaming_interval=0.32,
        stream_codec_frames=8,
        vocoder_left_context_frames=12,
        vocoder_right_context_frames=6,
    ),
    "faster": RuntimeTuning(
        buffer_seconds=1.0,
        stream_codec_frames=8,
        vocoder_left_context_frames=12,
        vocoder_right_context_frames=6,
    ),
    "onnx": RuntimeTuning(
        buffer_seconds=1.0,
        stream_codec_frames=8,
        vocoder_left_context_frames=12,
        vocoder_right_context_frames=6,
    ),
}

TUNING_FIELDS = tuple(RuntimeTuning.__dataclass_fields__.keys())


def defaults_for_backend(backend: BackendName) -> RuntimeTuning:
    return BACKEND_TUNING_DEFAULTS[backend]


def resolve_tuning(backend: BackendName, overrides: Any) -> RuntimeTuning:
    values = {}
    for field in TUNING_FIELDS:
        value = getattr(overrides, field, None)
        if value is not None:
            values[field] = value
    return replace(defaults_for_backend(backend), **values)

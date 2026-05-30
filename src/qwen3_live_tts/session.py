from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .audio import StreamController
from .backends import QwenBackend, TTSRequest
from .profiles import VoiceProfile
from .text import clean_markdown, split_text

ProgressCallback = Callable[[str], None]


@dataclass
class SessionResult:
    killed: bool
    output_path: Path | None
    audio_seconds: float
    elapsed_seconds: float
    chunks: int
    first_audio_seconds: float | None = None
    playback_start_seconds: float | None = None


class TTSSession:
    def __init__(
        self,
        backend: QwenBackend,
        profile: VoiceProfile,
        *,
        play: bool = True,
        buffer_seconds: float = 2.0,
        save_path: Path | None = None,
        chunk_chars: int = 1600,
        pause_ms: int = 220,
        style_context_chars: int = 360,
        lang: str = "english",
        max_tokens: int = 1536,
        streaming_interval: float = 0.32,
        stream_codec_frames: int = 8,
        vocoder_left_context_frames: int = 12,
        vocoder_right_context_frames: int = 6,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        raw_markdown: bool = False,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.backend = backend
        self.profile = profile
        self.play = play
        self.buffer_seconds = buffer_seconds
        self.save_path = save_path
        self.chunk_chars = chunk_chars
        self.pause_ms = pause_ms
        self.style_context_chars = max(0, int(style_context_chars))
        self.lang = lang
        self.max_tokens = max_tokens
        self.streaming_interval = streaming_interval
        self.stream_codec_frames = max(1, int(stream_codec_frames))
        self.vocoder_left_context_frames = max(0, int(vocoder_left_context_frames))
        self.vocoder_right_context_frames = max(0, int(vocoder_right_context_frames))
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.raw_markdown = raw_markdown
        self.progress = progress or (lambda _msg: None)
        self.cancel = threading.Event()
        self.controller: StreamController | None = None
        self.thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.started_at = 0.0
        self.finished_at = 0.0
        self.chunk_count = 0

    def start(self, text: str) -> None:
        self.thread = threading.Thread(target=self._run, args=(text,), daemon=True)
        self.started_at = time.perf_counter()
        self.thread.start()

    def _chunk_context(self, chunks: list[str], index: int) -> tuple[str, str]:
        if self.style_context_chars <= 0 or len(chunks) <= 1:
            return "", ""
        before = " ".join(chunks[max(0, index - 2) : index]).strip()
        after = " ".join(chunks[index + 1 : index + 3]).strip()
        return before[-self.style_context_chars :], after[: self.style_context_chars]

    def _run(self, text: str) -> None:
        try:
            if not self.raw_markdown:
                text = clean_markdown(text)
            chunks = split_text(text, self.chunk_chars)
            self.chunk_count = len(chunks)
            if not chunks:
                return

            # Hot load before creating audio stream so startup latency is visible in status.
            self.progress(f"Loading model {self.profile.model.resolved}")
            self.backend.load(self.profile.model.resolved)

            self.controller = StreamController(
                sample_rate=self.backend.sample_rate,
                start_buffer_seconds=self.buffer_seconds,
                auto_start=self.play,
            )
            silence = np.zeros(int(self.backend.sample_rate * self.pause_ms / 1000), dtype=np.float32)

            for idx, chunk in enumerate(chunks, start=1):
                if self.cancel.is_set():
                    break
                self.progress(f"Generating chunk {idx}/{len(chunks)}")
                context_before, context_after = self._chunk_context(chunks, idx - 1)
                request = TTSRequest(
                    text=chunk,
                    profile=self.profile,
                    lang=self.lang,
                    max_tokens=self.max_tokens,
                    streaming_interval=self.streaming_interval,
                    chunk_size=self.stream_codec_frames,
                    vocoder_left_context_frames=self.vocoder_left_context_frames,
                    vocoder_right_context_frames=self.vocoder_right_context_frames,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    top_p=self.top_p,
                    repetition_penalty=self.repetition_penalty,
                    context_before=context_before,
                    context_after=context_after,
                )
                for audio, sr in self.backend.generate(request):
                    if self.cancel.is_set():
                        break
                    self.controller.append(audio, sr)
                if self.cancel.is_set():
                    break
                if idx != len(chunks) and silence.size:
                    self.controller.append(silence, self.backend.sample_rate)

            if self.controller:
                self.controller.mark_finished()
                if self.play and not self.cancel.is_set():
                    self.controller.wait_until_played()
                if self.save_path and not self.cancel.is_set():
                    self.controller.save(self.save_path)
                if not self.cancel.is_set():
                    self.controller.close()
        except BaseException as exc:
            self.error = exc
        finally:
            self.finished_at = time.perf_counter()
            if self.cancel.is_set() and self.controller:
                self.controller.kill()

    def kill(self) -> None:
        self.cancel.set()
        if self.controller:
            self.controller.kill()

    def toggle_pause(self) -> bool:
        if not self.controller:
            return False
        return self.controller.toggle_pause()

    def seek(self, seconds: float) -> None:
        if self.controller:
            self.controller.seek(seconds)

    def save_now(self, path: Path) -> None:
        if self.controller:
            self.controller.save(path)

    def is_alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def join(self) -> None:
        if self.thread:
            self.thread.join()

    def result(self) -> SessionResult:
        elapsed = (self.finished_at or time.perf_counter()) - self.started_at if self.started_at else 0.0
        audio_seconds = self.controller.buffer.duration if self.controller else 0.0
        first_audio_seconds = None
        playback_start_seconds = None
        if self.controller and self.started_at:
            if self.controller.first_audio_at is not None:
                first_audio_seconds = self.controller.first_audio_at - self.started_at
            if self.controller.playback_started_at is not None:
                playback_start_seconds = self.controller.playback_started_at - self.started_at
        return SessionResult(
            killed=self.cancel.is_set(),
            output_path=self.save_path,
            audio_seconds=audio_seconds,
            elapsed_seconds=elapsed,
            chunks=self.chunk_count,
            first_audio_seconds=first_audio_seconds,
            playback_start_seconds=playback_start_seconds,
        )

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True)
class PlaybackStats:
    sample_rate: int
    cursor_seconds: float
    total_seconds: float
    generated_seconds: float
    buffered_ahead_seconds: float
    paused: bool
    playing: bool
    finished: bool
    killed: bool
    underflows: int


class InMemoryAudioBuffer:
    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = int(sample_rate)
        self._chunks: list[np.ndarray] = []
        self._total_samples = 0
        self._lock = threading.RLock()

    def append(self, audio: np.ndarray, sample_rate: int | None = None) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate is not None and int(sample_rate) != self.sample_rate:
            audio = self._resample(audio, int(sample_rate), self.sample_rate)
        if audio.size == 0:
            return
        with self._lock:
            self._chunks.append(audio)
            self._total_samples += int(audio.size)

    def _resample(self, audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        gcd = int(np.gcd(source_rate, target_rate))
        return resample_poly(audio, up=target_rate // gcd, down=source_rate // gcd).astype(np.float32)

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total_samples

    @property
    def duration(self) -> float:
        return self.total_samples / self.sample_rate

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._chunks).astype(np.float32, copy=False)

    def read_from(self, sample_offset: int, frames: int) -> np.ndarray:
        with self._lock:
            if frames <= 0 or sample_offset >= self._total_samples:
                return np.zeros(0, dtype=np.float32)
            output = np.zeros(min(frames, self._total_samples - sample_offset), dtype=np.float32)
            written = 0
            pos = 0
            for chunk in self._chunks:
                chunk_end = pos + len(chunk)
                if chunk_end <= sample_offset:
                    pos = chunk_end
                    continue
                start_in_chunk = max(0, sample_offset - pos)
                take = min(len(chunk) - start_in_chunk, len(output) - written)
                output[written : written + take] = chunk[start_in_chunk : start_in_chunk + take]
                written += take
                pos = chunk_end
                if written >= len(output):
                    break
            return output[:written]

    def save(self, path: str | Path) -> None:
        sf.write(str(Path(path).expanduser()), self.snapshot(), self.sample_rate)


class StreamController:
    def __init__(
        self,
        sample_rate: int,
        start_buffer_seconds: float = 2.0,
        blocksize: int = 1024,
        auto_start: bool = True,
    ) -> None:
        self.buffer = InMemoryAudioBuffer(sample_rate)
        self.start_buffer_samples = int(start_buffer_seconds * sample_rate)
        self.blocksize = blocksize
        self.auto_start = auto_start
        self.cursor = 0
        self.paused = False
        self.playing = False
        self.finished = False
        self.killed = False
        self.underflows = 0
        self.first_audio_at: float | None = None
        self.playback_started_at: float | None = None
        self._lock = threading.RLock()
        self._stream = None

    def append(self, audio: np.ndarray, sample_rate: int | None = None) -> None:
        if self.killed:
            return
        if self.first_audio_at is None:
            self.first_audio_at = time.perf_counter()
        self.buffer.append(audio, sample_rate)
        if self.auto_start and not self.playing and self.buffer.total_samples >= self.start_buffer_samples:
            self.start()

    def start(self) -> None:
        with self._lock:
            if self.playing or self.killed:
                return
            try:
                import sounddevice as sd
            except ImportError as e:
                raise RuntimeError("sounddevice is required for playback") from e
            self._stream = sd.OutputStream(
                samplerate=self.buffer.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
                callback=self._callback,
            )
            self._stream.start()
            self.playing = True
            self.playback_started_at = time.perf_counter()

    def _callback(self, outdata: np.ndarray, frames: int, _time, _status) -> None:
        out = np.zeros(frames, dtype=np.float32)
        with self._lock:
            if self.killed or self.paused:
                outdata[:, 0] = out
                return
            chunk = self.buffer.read_from(self.cursor, frames)
            if len(chunk) > 0:
                out[: len(chunk)] = chunk
                self.cursor += len(chunk)
            if len(chunk) < frames and not self.finished:
                self.underflows += 1
        outdata[:, 0] = out

    def pause(self) -> None:
        with self._lock:
            self.paused = True

    def resume(self) -> None:
        with self._lock:
            self.paused = False
            if not self.playing and not self.killed:
                self.start()

    def toggle_pause(self) -> bool:
        with self._lock:
            self.paused = not self.paused
            return self.paused

    def seek(self, seconds: float) -> None:
        with self._lock:
            target = self.cursor + int(seconds * self.buffer.sample_rate)
            self.cursor = max(0, min(target, self.buffer.total_samples))

    def kill(self) -> None:
        with self._lock:
            self.killed = True
            self.finished = True
        self.close()

    def mark_finished(self) -> None:
        with self._lock:
            self.finished = True
            should_start = self.auto_start and self.buffer.total_samples > 0 and not self.playing and not self.killed
        if should_start:
            self.start()

    def wait_until_played(self) -> None:
        while True:
            with self._lock:
                done = self.killed or (self.finished and self.cursor >= self.buffer.total_samples)
            if done:
                return
            time.sleep(0.05)

    def close(self) -> None:
        stream = None
        with self._lock:
            stream = self._stream
            self._stream = None
            self.playing = False
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def save(self, path: str | Path) -> None:
        self.buffer.save(path)

    def stats(self) -> PlaybackStats:
        with self._lock:
            total = self.buffer.total_samples
            ahead = max(0, total - self.cursor)
            return PlaybackStats(
                sample_rate=self.buffer.sample_rate,
                cursor_seconds=self.cursor / self.buffer.sample_rate,
                total_seconds=total / self.buffer.sample_rate,
                generated_seconds=total / self.buffer.sample_rate,
                buffered_ahead_seconds=ahead / self.buffer.sample_rate,
                paused=self.paused,
                playing=self.playing,
                finished=self.finished,
                killed=self.killed,
                underflows=self.underflows,
            )

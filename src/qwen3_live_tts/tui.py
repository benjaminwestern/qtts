from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import readchar
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .backends import QwenBackend
from .clipboard import read_clipboard_text
from .models import ModelManager
from .profiles import VoiceProfile, list_voice_profiles, resolve_voice_profile
from .session import TTSSession

console = Console()


def profile_table(raw_profiles: dict[str, dict]) -> Table:
    table = Table(title="Voices")
    table.add_column("Name", style="cyan")
    table.add_column("Mode", style="magenta")
    table.add_column("Description")
    for name, mode, desc in list_voice_profiles(raw_profiles):
        table.add_row(name, mode, desc)
    return table


def choose_voice(raw_profiles: dict[str, dict], current: str) -> str:
    console.print(profile_table(raw_profiles))
    value = console.input(f"Voice [{current}]: ").strip()
    return value or current


def prompt_multiline() -> str:
    console.print("Paste text. Finish with a blank line or press Ctrl-D/EOF:", style="bold")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line:
            break
        lines.append(line)
    return "\n".join(lines)


def key_reader(keys: queue.Queue[str], stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            key = readchar.readkey()
        except Exception:
            return
        keys.put(key)


def session_panel(session: TTSSession, status: str, voice: VoiceProfile) -> Panel:
    stats = session.controller.stats() if session.controller else None
    text = Text()
    text.append(f"Voice: {voice.name} ({voice.mode})\n", style="bold cyan")
    text.append(f"Model: {voice.model.resolved}\n", style="dim")
    text.append(f"Status: {status}\n")
    if stats:
        text.append(f"Generated: {stats.generated_seconds:6.2f}s  Cursor: {stats.cursor_seconds:6.2f}s\n")
        text.append(f"Ahead: {stats.buffered_ahead_seconds:5.2f}s  Underflows: {stats.underflows}\n")
        text.append(f"Paused: {stats.paused}  Playing: {stats.playing}  Finished: {stats.finished}\n")
        if session.started_at and session.controller:
            first = session.controller.first_audio_at
            playback = session.controller.playback_started_at
            if first is not None:
                text.append(f"First audio: {first - session.started_at:5.2f}s  ", style="green")
            if playback is not None:
                text.append(f"Playback start: {playback - session.started_at:5.2f}s", style="green")
            if first is not None or playback is not None:
                text.append("\n")
    text.append(
        "\nKeys: [space]=pause/resume  [b]=back 15s  [f]=forward 15s  [s]=save now  [k]=kill\n",
        style="yellow",
    )
    return Panel(text, title="Qwen3 Live TTS", border_style="green")


def run_session_interactive(session: TTSSession, text: str, export_path: Path | None, voice: VoiceProfile) -> None:
    keys: queue.Queue[str] = queue.Queue()
    stop_keys = threading.Event()
    status_holder = {"status": "starting"}

    def progress(msg: str) -> None:
        status_holder["status"] = msg

    session.progress = progress
    reader = threading.Thread(target=key_reader, args=(keys, stop_keys), daemon=True)
    reader.start()
    session.start(text)

    try:
        with Live(
            session_panel(session, status_holder["status"], voice), refresh_per_second=5, console=console
        ) as live:
            while session.is_alive():
                while not keys.empty():
                    key = keys.get()
                    if key == " ":
                        paused = session.toggle_pause()
                        status_holder["status"] = "paused" if paused else "resumed"
                    elif key.lower() == "b" or key == readchar.key.LEFT:
                        session.seek(-15)
                        status_holder["status"] = "back 15s"
                    elif key.lower() == "f" or key == readchar.key.RIGHT:
                        session.seek(15)
                        status_holder["status"] = "forward 15s"
                    elif key.lower() == "s":
                        path = export_path or Path("qwen3-live-export.wav")
                        session.save_now(path)
                        status_holder["status"] = f"saved {path}"
                    elif key.lower() == "k" or key == readchar.key.CTRL_C:
                        session.kill()
                        status_holder["status"] = "killed"
                live.update(session_panel(session, status_holder["status"], voice))
                time.sleep(0.1)
            session.join()
            if session.error:
                status_holder["status"] = f"error: {session.error}"
            else:
                result = session.result()
                status = f"done: {result.audio_seconds:.2f}s audio in {result.elapsed_seconds:.2f}s"
                if result.playback_start_seconds is not None:
                    status += f"; playback started at {result.playback_start_seconds:.2f}s"
                elif result.first_audio_seconds is not None:
                    status += f"; first audio at {result.first_audio_seconds:.2f}s"
                status_holder["status"] = status
            live.update(session_panel(session, status_holder["status"], voice))
            time.sleep(0.5)
    except KeyboardInterrupt:
        session.kill()
        session.join()
    finally:
        stop_keys.set()


def interactive_menu(
    raw_profiles: dict[str, dict],
    model_manager: ModelManager,
    backend: QwenBackend,
    profile_file: Path,
    default_voice: str,
    *,
    buffer_seconds: float = 2.0,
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
    model_override: str | None = None,
    instruct_override: str | None = None,
    speaker_override: str | None = None,
    ref_audio_override: str | None = None,
    ref_text_override: str | None = None,
    ref_text_file_override: str | None = None,
) -> None:
    current_voice = default_voice
    console.print(
        Panel(
            "Qwen3 Live TTS\nHot-loaded Qwen3-TTS reader for docs, voice clone, VoiceDesign, and presets.",
            border_style="cyan",
        )
    )

    def resolve_current_profile() -> VoiceProfile:
        return resolve_voice_profile(
            current_voice,
            raw_profiles,
            profile_file.parent,
            model_manager,
            model_override=model_override,
            instruct_override=instruct_override,
            speaker_override=speaker_override,
            ref_audio_override=ref_audio_override,
            ref_text_override=ref_text_override,
            ref_text_file_override=ref_text_file_override,
        )

    def hot_load_current_model() -> None:
        profile = resolve_current_profile()
        console.print(f"Hot-loading model: {profile.model.resolved}", style="dim")
        backend.load(profile.model.resolved)

    # Hot-load default profile to reduce TTFT before first read.
    try:
        hot_load_current_model()
    except Exception as exc:
        console.print(f"Hot-load skipped: {exc}", style="yellow")

    while True:
        console.print(
            "\n[bold]Commands[/bold]: [t] text  [c] clipboard  [f] file  [v] voice  "
            "[l] list voices  [p] pull model  [q] quit"
        )
        choice = console.input(f"Voice={current_voice}> ").strip().lower()
        if choice == "q":
            return
        if choice == "l":
            console.print(profile_table(raw_profiles))
            continue
        if choice == "v":
            current_voice = choose_voice(raw_profiles, current_voice)
            try:
                hot_load_current_model()
            except Exception as exc:
                console.print(f"Hot-load skipped: {exc}", style="yellow")
            continue
        if choice == "p":
            profile = resolve_current_profile()
            path = model_manager.ensure(profile.model.requested)
            console.print(f"Pulled/resolved {profile.model.resolved}: {path}")
            backend.load(profile.model.resolved)
            continue
        if choice not in ("t", "c", "f"):
            continue

        if choice == "t":
            text = prompt_multiline()
        elif choice == "c":
            try:
                text = read_clipboard_text()
            except Exception as exc:
                console.print(f"Clipboard read failed: {exc}", style="red")
                continue
            if not text.strip():
                console.print("Clipboard is empty.", style="yellow")
                continue
        else:
            file_path = console.input("File path: ").strip()
            text = Path(file_path).expanduser().read_text(encoding="utf-8")

        save = console.input("Export WAV? [y/N]: ").strip().lower() == "y"
        export_path = Path(console.input("Output path [readout.wav]: ").strip() or "readout.wav") if save else None
        profile = resolve_current_profile()
        session = TTSSession(
            backend,
            profile,
            play=True,
            buffer_seconds=buffer_seconds,
            save_path=export_path,
            chunk_chars=chunk_chars,
            pause_ms=pause_ms,
            style_context_chars=style_context_chars,
            lang=lang,
            max_tokens=max_tokens,
            streaming_interval=streaming_interval,
            stream_codec_frames=stream_codec_frames,
            vocoder_left_context_frames=vocoder_left_context_frames,
            vocoder_right_context_frames=vocoder_right_context_frames,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            raw_markdown=raw_markdown,
        )
        run_session_interactive(session, text, export_path, profile)

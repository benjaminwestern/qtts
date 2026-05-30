from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path

from huggingface_hub import snapshot_download
from rich.console import Console

from .backends import create_backend
from .clipboard import write_clipboard_text
from .models import ModelManager, default_backend
from .profiles import load_voice_profiles, qtts_voice_dir, resolve_voice_profile, seed_voice_profiles
from .session import TTSSession
from .stt import (
    STTRequest,
    create_stt_backend,
    default_stt_backend,
    ensure_stt_model,
    record_microphone,
    record_microphone_until_stop,
    resolve_stt_model,
)
from .text import read_text_input
from .tui import interactive_menu, profile_table, run_session_interactive
from .tuning import resolve_tuning

console = Console()
status_console = Console(stderr=True)


def _copy_arg(args: list[str], name: str, value: str | None) -> None:
    if value is not None:
        args.extend([name, value])


def expand_agent_command(argv: list[str] | None = None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in {"say", "listen"}:
        return raw

    command, rest = raw[0], raw[1:]
    if command == "say":
        parser = argparse.ArgumentParser(
            prog="qtts say",
            description="Speak text out loud. This is the agent-to-human path.",
        )
        parser.add_argument("words", nargs="*", help="Text to speak")
        parser.add_argument("--text", help="Text to speak")
        parser.add_argument("--file", help="File to read aloud")
        parser.add_argument("--voice", default="agent", help="Voice profile name")
        parser.add_argument("--save", nargs="?", const="readout.wav", help="Optional WAV export path")
        parser.add_argument("--play", action="store_true", help="Play while generating; this is already the default")
        parser.add_argument("--no-play", action="store_true", help="Generate without playback")
        args = parser.parse_args(rest)
        if args.words and (args.text or args.file):
            parser.error("use positional text, --text, or --file, not more than one")
        if args.text and args.file:
            parser.error("use --text or --file, not both")
        if not args.words and not args.text and not args.file and sys.stdin.isatty():
            parser.error("provide text, --text, --file, or pipe text on stdin")

        expanded = ["--voice", args.voice]
        if args.words:
            expanded.extend(["--text", " ".join(args.words)])
        _copy_arg(expanded, "--text", args.text)
        _copy_arg(expanded, "--file", args.file)
        if args.save is not None:
            expanded.extend(["--save", args.save])
        if args.play:
            expanded.append("--play")
        if args.no_play:
            expanded.append("--no-play")
        return expanded

    parser = argparse.ArgumentParser(
        prog="qtts listen",
        description="Record or read speech and print the transcript. This is the human-to-agent path.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", help="Audio file to transcribe instead of recording the microphone")
    source.add_argument("--seconds", type=float, help="Record the microphone for a fixed number of seconds")
    parser.add_argument("--transcript", help="Write transcript to this text file")
    parser.add_argument("--clipboard", action="store_true", help="Copy transcript to clipboard")
    parser.add_argument("--save-audio", dest="audio_save", help="Save recorded microphone audio to this WAV path")
    args = parser.parse_args(rest)
    if args.audio and args.audio_save:
        parser.error("--save-audio is only valid when recording")

    expanded = ["--stt"]
    if args.audio:
        expanded.extend(["--audio", args.audio])
    elif args.seconds is not None:
        expanded.extend(["--record-seconds", str(args.seconds)])
    else:
        expanded.append("--record")
    _copy_arg(expanded, "--audio-save", args.audio_save)
    _copy_arg(expanded, "--transcript", args.transcript)
    if args.clipboard:
        expanded.append("--clipboard")
    return expanded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS reader and Parakeet STT CLI",
        epilog=(
            "Primary CLI surface:\n"
            '  qtts say "Agent message to speak"\n'
            "  qtts listen\n"
            "  qtts seed my-voices\n"
            "  qtts pull\n\n"
            "Advanced flags remain available for model/backend tuning, exports, and voice experiments."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--profiles",
        action="append",
        default=[],
        help="Extra voice profile JSON path. Built-in voices and ~/.config/qtts/voices/*.json are loaded automatically",
    )
    parser.add_argument("--voice", default="agent", help="Voice profile name")
    parser.add_argument("--text", help="Text to speak")
    parser.add_argument("--file", help="File to read aloud")
    parser.add_argument("--interactive", action="store_true", help="Open menu UI")
    parser.add_argument("--list-voices", action="store_true", help="List voices and exit")
    parser.add_argument("--pull", action="store_true", help="Download/pull the selected model and exit")
    parser.add_argument(
        "--pull-all", action="store_true", help="Download/pull all models referenced by profiles and exit"
    )
    parser.add_argument("--refresh", action="store_true", help="Force model re-download when pulling")
    parser.add_argument(
        "--backend",
        choices=["mlx", "faster", "onnx"],
        default=None,
        help="Override backend; default is mlx on macOS, faster on Windows CUDA, onnx on Windows without CUDA",
    )
    parser.add_argument(
        "--onnx-provider",
        choices=["auto", "directml", "openvino", "cpu"],
        default="auto",
        help="ONNX provider preference when --backend onnx",
    )
    parser.add_argument("--play", action="store_true", help="Play while generating")
    parser.add_argument("--no-play", action="store_true", help="Do not play, only generate/save if --save is set")
    parser.add_argument(
        "--buffer-seconds",
        type=float,
        default=None,
        help="Start playback after this much generated audio; backend default is 1.0",
    )
    parser.add_argument(
        "--save",
        nargs="?",
        const="readout.wav",
        help="Save WAV export path. Uses readout.wav if no path is given",
    )
    parser.add_argument("--out", help=argparse.SUPPRESS)
    parser.add_argument(
        "--chunk-chars", type=int, default=None, help="Long-doc text chunk size; backend default is 1600"
    )
    parser.add_argument(
        "--pause-ms", type=int, default=None, help="Silence between generated text chunks; default is 220"
    )
    parser.add_argument(
        "--style-context-chars",
        type=int,
        default=None,
        help="Previous/upcoming text chars passed as non-spoken style context per chunk; default is 360, 0 disables",
    )
    parser.add_argument(
        "--lang", default=None, help="Language code; backend default is english. Use auto only for model detection"
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="Max Qwen codec tokens per text chunk")
    parser.add_argument("--streaming-interval", type=float, default=None, help="TTS stream interval seconds")
    parser.add_argument(
        "--stream-codec-frames",
        type=int,
        default=None,
        help="Codec frames per backend flush; lower is lower latency, higher is smoother. Default is 8",
    )
    parser.add_argument(
        "--vocoder-left-context-frames",
        type=int,
        default=None,
        help="ONNX sliding vocoder left-context frames. Default is 12",
    )
    parser.add_argument(
        "--vocoder-right-context-frames",
        type=int,
        default=None,
        help="ONNX sliding vocoder lookahead frames. Default is 6",
    )
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature. Default is 0.9")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling. Default is 50")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling. Default is 1.0")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty. Default is 1.05")
    parser.add_argument("--show-tuning", action="store_true", help="Print effective backend tuning defaults and exit")
    parser.add_argument("--raw-markdown", action="store_true", help="Do not strip markdown syntax before reading")
    parser.add_argument("--model", help="Override model alias or HF/local model id")
    parser.add_argument("--instruct", help="Override as VoiceDesign instruction")
    parser.add_argument("--speaker", help="Override as CustomVoice preset speaker")
    parser.add_argument("--ref-audio", help="Override as voice clone reference WAV")
    parser.add_argument("--ref-text", help="Voice clone reference transcript")
    parser.add_argument("--ref-text-file", help="Voice clone reference transcript file")

    stt = parser.add_argument_group("STT / Parakeet")
    stt.add_argument("--stt", action="store_true", help="Run speech-to-text instead of TTS")
    stt.add_argument("--audio", help="Audio file to transcribe")
    stt.add_argument(
        "--record",
        action="store_true",
        help="Record microphone audio until Enter or Ctrl-C, then transcribe",
    )
    stt.add_argument(
        "--record-seconds", type=float, help="Record microphone audio for this many seconds, then transcribe"
    )
    stt.add_argument("--audio-save", help="Optional WAV path for recorded microphone audio")
    stt.add_argument("--transcript", help="Write transcript to this text file")
    stt.add_argument("--clipboard", action="store_true", help="Copy transcript to clipboard")
    stt.add_argument(
        "--stt-backend",
        choices=["mlx", "nano"],
        default=None,
        help="STT backend; default is mlx on macOS, nano elsewhere",
    )
    stt.add_argument("--stt-model", default="parakeet-v3", help="STT model alias or Hugging Face model id")
    stt.add_argument("--stt-device", default="auto", help="nano-parakeet device: auto, cuda, or cpu")
    stt.add_argument("--stt-lang", default=None, help="Optional STT language hint")
    return parser


def run_seed(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="qtts seed",
        description="Write bundled voice profiles to ~/.config/qtts/voices/<name>.json",
    )
    parser.add_argument("name", nargs="?", default="default", help="Seed file name without .json; default is default")
    parser.add_argument("--force", action="store_true", help="Overwrite the seed file if it already exists")
    args = parser.parse_args(argv)

    try:
        path = seed_voice_profiles(args.name, force=args.force)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f"Seeded voices: {path}")
    print(f"Voice files are loaded automatically from: {qtts_voice_dir()}")


def run_pull(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="qtts pull",
        description="Download TTS and STT Hugging Face models for this machine into the local cache",
    )
    parser.add_argument("--voice", help="Pull only the model for this voice")
    parser.add_argument("--profiles", action="append", default=[], help="Extra voice profile JSON path")
    parser.add_argument("--backend", choices=["mlx", "faster", "onnx"], default=None, help="TTS backend to pull for")
    parser.add_argument("--stt-backend", choices=["mlx", "nano"], default=None, help="STT backend to pull for")
    parser.add_argument("--stt-model", default="parakeet-v3", help="STT model alias or Hugging Face model id")
    parser.add_argument("--tts-only", action="store_true", help="Only pull TTS models")
    parser.add_argument("--stt-only", action="store_true", help="Only pull the STT model")
    parser.add_argument("--refresh", action="store_true", help="Force Hugging Face re-download")
    args = parser.parse_args(argv)
    if args.tts_only and args.stt_only:
        parser.error("use --tts-only or --stt-only, not both")

    if not args.stt_only:
        backend_name = args.backend or default_backend()
        model_manager = ModelManager(backend_name)
        raw_profiles = load_voice_profiles([Path(path) for path in args.profiles])
        if args.voice:
            if args.voice not in raw_profiles:
                parser.error(f"unknown voice {args.voice!r}")
            model_name = str(raw_profiles[args.voice].get("model", "custom-1.7b"))
            path = model_manager.ensure(model_name, refresh=args.refresh)
            print(f"TTS {model_name}: {path}")
        else:
            for model_name, path in model_manager.ensure_for_profiles(raw_profiles, refresh=args.refresh):
                print(f"TTS {model_name}: {path}")
        if backend_name == "onnx":
            path = snapshot_download(
                "zukky/Qwen3-TTS-ONNX-DLL",
                allow_patterns=["onnx_kv_06b/tokenizer12hz_encode.onnx"],
                force_download=args.refresh,
            )
            print(f"TTS onnx-clone-tokenizer: {path}")

    if not args.tts_only:
        stt_backend_name = args.stt_backend or default_stt_backend()
        path = ensure_stt_model(args.stt_model, stt_backend_name, refresh=args.refresh)
        print(f"STT {args.stt_model}: {path}")


def run_stt(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    sources = [args.audio is not None, args.record, args.record_seconds is not None]
    if sum(sources) != 1:
        parser.error("--stt requires exactly one of --audio, --record, or --record-seconds")
    if args.audio and args.audio_save:
        parser.error("--audio-save is only valid with --record or --record-seconds")

    audio_path: Path
    if args.record:
        save_path = Path(args.audio_save).expanduser().resolve() if args.audio_save else None
        status_console.print("Recording from microphone. Press Enter or Ctrl-C to stop...", style="dim")
        audio_path = record_microphone_until_stop(save_path)
    elif args.record_seconds is not None:
        save_path = Path(args.audio_save).expanduser().resolve() if args.audio_save else None
        status_console.print(f"Recording {args.record_seconds:.1f}s from microphone...", style="dim")
        audio_path = record_microphone(args.record_seconds, save_path)
    else:
        audio_path = Path(args.audio).expanduser().resolve()

    stt_backend_name = args.stt_backend or default_stt_backend()
    model = resolve_stt_model(args.stt_model, stt_backend_name)
    backend = create_stt_backend(stt_backend_name, device=args.stt_device)
    status_console.print(f"Loading STT model {model.resolved}", style="dim")
    with redirect_stdout(sys.stderr):
        result = backend.transcribe(STTRequest(audio_path=audio_path, model=model, language=args.stt_lang))

    text = result.text.strip()
    if args.transcript:
        transcript_path = Path(args.transcript).expanduser().resolve()
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
        status_console.print(f"Transcript saved: {transcript_path}", style="dim")
    if args.clipboard:
        write_clipboard_text(text)
        status_console.print("Transcript copied to clipboard", style="dim")

    print(text)


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "seed":
        run_seed(raw_argv[1:])
        return
    if raw_argv and raw_argv[0] == "pull":
        run_pull(raw_argv[1:])
        return

    parser = build_parser()
    args = parser.parse_args(expand_agent_command(raw_argv))
    if args.stt:
        run_stt(args, parser)
        return

    backend_name = args.backend or default_backend()
    tuning = resolve_tuning(backend_name, args)
    extra_profiles = [Path(path) for path in args.profiles]
    raw_profiles = load_voice_profiles(extra_profiles)
    profile_path = extra_profiles[-1].expanduser().resolve() if extra_profiles else qtts_voice_dir() / "default.json"
    model_manager = ModelManager(backend_name)

    if args.list_voices:
        console.print(profile_table(raw_profiles))
        return

    if args.show_tuning:
        console.print(f"Backend: {backend_name}")
        for name, value in tuning.__dict__.items():
            console.print(f"{name}: {value}")
        return

    backend = create_backend(backend_name, onnx_provider=args.onnx_provider)

    if args.pull_all:
        for model, path in model_manager.ensure_for_profiles(raw_profiles, refresh=args.refresh):
            console.print(f"{model}: {path}")
        return

    if args.pull:
        if args.voice not in raw_profiles:
            raise ValueError(f"Unknown voice profile {args.voice!r}")
        model_name = args.model or str(raw_profiles[args.voice].get("model", "custom-1.7b"))
        path = model_manager.ensure(model_name, refresh=args.refresh)
        console.print(f"{model_manager.resolve(model_name).resolved}: {path}")
        return

    profile = resolve_voice_profile(
        args.voice,
        raw_profiles,
        profile_path.parent,
        model_manager,
        model_override=args.model,
        instruct_override=args.instruct,
        speaker_override=args.speaker,
        ref_audio_override=args.ref_audio,
        ref_text_override=args.ref_text,
        ref_text_file_override=args.ref_text_file,
    )

    if args.interactive or (not args.text and not args.file and sys.stdin.isatty()):
        interactive_menu(
            raw_profiles,
            model_manager,
            backend,
            profile_path,
            args.voice,
            buffer_seconds=tuning.buffer_seconds,
            chunk_chars=tuning.chunk_chars,
            pause_ms=tuning.pause_ms,
            style_context_chars=tuning.style_context_chars,
            lang=tuning.lang,
            max_tokens=tuning.max_tokens,
            streaming_interval=tuning.streaming_interval,
            stream_codec_frames=tuning.stream_codec_frames,
            vocoder_left_context_frames=tuning.vocoder_left_context_frames,
            vocoder_right_context_frames=tuning.vocoder_right_context_frames,
            temperature=tuning.temperature,
            top_k=tuning.top_k,
            top_p=tuning.top_p,
            repetition_penalty=tuning.repetition_penalty,
            raw_markdown=args.raw_markdown,
            model_override=args.model,
            instruct_override=args.instruct,
            speaker_override=args.speaker,
            ref_audio_override=args.ref_audio,
            ref_text_override=args.ref_text,
            ref_text_file_override=args.ref_text_file,
        )
        return

    text = read_text_input(args.text, args.file) if (args.text or args.file) else sys.stdin.read()
    play = args.play or not args.no_play
    save_target = args.save or args.out
    save_path = Path(save_target).expanduser().resolve() if save_target else None
    session = TTSSession(
        backend,
        profile,
        play=play,
        buffer_seconds=tuning.buffer_seconds,
        save_path=save_path,
        chunk_chars=tuning.chunk_chars,
        pause_ms=tuning.pause_ms,
        style_context_chars=tuning.style_context_chars,
        lang=tuning.lang,
        max_tokens=tuning.max_tokens,
        streaming_interval=tuning.streaming_interval,
        stream_codec_frames=tuning.stream_codec_frames,
        vocoder_left_context_frames=tuning.vocoder_left_context_frames,
        vocoder_right_context_frames=tuning.vocoder_right_context_frames,
        temperature=tuning.temperature,
        top_k=tuning.top_k,
        top_p=tuning.top_p,
        repetition_penalty=tuning.repetition_penalty,
        raw_markdown=args.raw_markdown,
        progress=lambda msg: console.print(msg, style="dim"),
    )
    if play:
        run_session_interactive(session, text, save_path, profile)
    else:
        session.start(text)
        session.join()
        if session.error:
            raise session.error
        result = session.result()
        console.print(f"Done: {result.audio_seconds:.2f}s audio in {result.elapsed_seconds:.2f}s")


if __name__ == "__main__":
    main()

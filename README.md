# Qwen3 Live TTS

Standalone Python CLI for two jobs:

1. **TTS:** text/file in -> Qwen3-TTS audio out
2. **STT:** microphone/audio file in -> Parakeet transcript out

It runs on:

- macOS Apple Silicon: MLX
- Windows NVIDIA: CUDA/faster-qwen3-tts
- Windows Intel/AMD/non-CUDA: ONNX Runtime DirectML, OpenVINO, or CPU

The tight speech surface is two verbs, with one setup command for editable voices:

```bash
uv run qtts say "Agent message to speak"
uv run qtts listen
uv run qtts seed my-voices
uv run qtts pull
```

The CLI auto-selects sensible defaults. You should not need `--backend` or `--stt-backend` for normal use.

## Start here

```bash
cd qwen3-live-tts
mise install
mise run setup
mise run smoke
```

That is the onboarding path. `mise run setup` detects the machine and installs the right optional dependencies.

Setup choices:

- macOS -> MLX TTS + MLX Parakeet STT
- Windows with `nvidia-smi` -> NVIDIA/CUDA TTS + nano Parakeet STT
- Windows without `nvidia-smi` -> ONNX DirectML TTS + nano Parakeet STT

If detection is wrong, force a setup:

```bash
mise run setup-macos
mise run setup-windows-nvidia
mise run setup-windows-directml
mise run setup-windows-openvino
```

There is also `mise run setup-cpu` for ONNX CPU experiments. Linux is out of scope for this release.

## Daily commands

Seed editable voice profiles into your user config:

```bash
uv run qtts seed my-voices
# writes ~/.config/qtts/voices/my-voices.json
```

Any voice in `~/.config/qtts/voices/*.json` is loaded automatically and can be used with `--voice`.

Pre-download the current platform's TTS and STT Hugging Face models:

```bash
uv run qtts pull
```

Agent to speech:

```bash
uv run qtts say "I finished the task."
```

Speech to agent. This records until Enter/Ctrl-C and prints the transcript to stdout:

```bash
uv run qtts listen
# or: mise run stt
```

Speech to clipboard:

```bash
uv run qtts listen --clipboard
# or: mise run stt-clipboard
```

Read a file aloud:

```bash
uv run qtts say --file README.md --voice warm-narrator
```

Save TTS WAV without playback:

```bash
uv run qtts say "Save this" --voice aiden --no-play --save output.wav
```

Transcribe an audio file:

```bash
uv run qtts listen --audio input.wav
```

Transcribe to file, clipboard, or both:

```bash
uv run qtts listen --audio input.wav --transcript transcript.txt
uv run qtts listen --audio input.wav --clipboard
uv run qtts listen --audio input.wav --transcript transcript.txt --clipboard
```

Record and keep the captured WAV:

```bash
uv run qtts listen --save-audio mic.wav --clipboard
```

Fixed-duration recording is available for scripts:

```bash
uv run qtts listen --seconds 8
```

Open the full TTS menu:

```bash
mise run menu
```

## Agent-friendly contract

For cross-platform agent calls, use only this small contract:

```bash
uv run qtts say "message to speak"
uv run qtts listen
uv run qtts listen --clipboard
```

`listen` prints only the transcript to stdout. Status messages such as recording, loading, and saved paths go to stderr, so an agent can safely read stdout as the human reply.

## Scope

This tool does:

- Speak agent text aloud through Qwen3-TTS.
- Turn microphone or audio-file speech into a Parakeet transcript.
- Return STT output on stdout, clipboard, a transcript file, or all three.
- Optionally save generated TTS WAVs and captured microphone WAVs.
- Run locally on macOS and Windows through platform-specific backends.

This tool does not:

- Run an always-on wake-word listener.
- Stream partial STT transcripts yet.
- Run a full autonomous conversation loop.
- Chain TTS output back into STT.
- Bundle multi-GB model files into the repository.
- Support Linux in this release. macOS and Windows are the supported targets.

## Installable CLI bundles

Build on the same OS you plan to run on. Do not cross-compile these bundles.

Models are not bundled. The CLI downloads Qwen/Parakeet models lazily into the Hugging Face cache on first use. To pre-download them, run `uv run qtts pull`.

macOS:

```bash
mise run setup-macos
mise run package
mise run install-cli
qtts say "Hello from the installed CLI."
```

`mise run install-cli` copies `dist/qtts` to `~/.local/share/qtts/qtts`, creates `~/.local/bin/qtts`, and adds `~/.local/bin` to your shell profile if needed. Restart your terminal after the first install.

Windows NVIDIA:

```powershell
mise run setup-windows-nvidia
mise run package
mise run install-cli
qtts say "Hello from the installed CLI."
```

Windows DirectML:

```powershell
mise run setup-windows-directml
mise run package
mise run install-cli
qtts say "Hello from the installed CLI."
```

On Windows, `mise run install-cli` copies `dist\qtts` to `%LOCALAPPDATA%\Programs\qtts` and adds that directory to the user PATH. Restart PowerShell after the first install.

Optional one-file executable:

```bash
uv run --with pyinstaller python scripts/package.py --onefile
```

The default PyInstaller `onedir` build is safer for ML/audio dependencies. Use `--onefile` only after the onedir build works on the target machine.

Installer wrapper options:

- macOS: sign/notarise the bundle, then wrap it in `.pkg` or `.dmg`.
- Windows: wrap `dist/qtts` with Inno Setup, WiX, or MSIX.

## Voice modes

Preset Qwen speaker:

```bash
uv run qtts say "Hello." --voice aiden
```

VoiceDesign/style prompt:

```bash
uv run qtts \
  --instruct "A quiet, thoughtful male narrator with a warm baritone" \
  --text "Rest is my new superpower." \
  --play
```

Voice clone from WAV + transcript:

```bash
uv run qtts \
  --ref-audio voices/my-voice.wav \
  --ref-text-file voices/reference.txt \
  --text "This is an AI speaking with my voice." \
  --play
```

Voice profiles are loaded from three places, in this order:

1. Bundled defaults in the package.
2. User config files in `~/.config/qtts/voices/*.json`.
3. Any extra file passed with `--profiles path/to/voices.json`.

Seed editable defaults:

```bash
uv run qtts seed my-voices
```

Then edit:

```bash
~/.config/qtts/voices/my-voices.json
```

A config file can contain many voices:

```json
{
  "agent": {
    "mode": "design",
    "model": "voice-design-1.7b",
    "instruct": "A concise, warm agent voice"
  }
}
```

Or one voice named after the file. This file creates `--voice agent`:

```bash
~/.config/qtts/voices/agent.json
```

```json
{
  "mode": "design",
  "model": "voice-design-1.7b",
  "instruct": "A concise, warm agent voice"
}
```

Use it directly:

```bash
uv run qtts say "I finished the task." --voice agent
```

List loaded voices with:

```bash
mise run voices
```

## If you do not want mise

Use `uv` directly.

macOS:

```bash
uv sync --extra macos --group dev
```

Windows NVIDIA:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv sync --extra windows --extra stt-nano --group dev
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Windows Intel/AMD/non-CUDA DirectML:

```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv sync --extra onnx-directml --extra stt-nano --group dev
```

OpenVINO or CPU:

```bash
uv sync --extra onnx-openvino --extra stt-nano --group dev
uv sync --extra onnx-cpu --extra stt-nano --group dev
```

## Useful checks

This repo intentionally keeps validation lightweight. `mise run check` runs static checks; use the runtime smoke commands for real backend validation.

```bash
mise run tuning
mise run check
mise run smoke
```

Pull current-platform TTS and STT models:

```bash
uv run qtts pull
```

Pull just one voice model or just the STT model:

```bash
uv run qtts pull --voice aiden --tts-only
uv run qtts pull --stt-only
```

## Notes

- Default TTS voice is `agent`, a concise VoiceDesign profile for short agent replies.
- Default TTS playback is in-memory only. Add `--save path.wav` when you want a WAV.
- Default TTS language is `english`, because `auto` was less stable for local English reads.
- Long documents are chunked and given non-spoken style context to reduce tone resets.
- ONNX DirectML uses a hybrid path: language/code prediction on DirectML, vocoder on CPU for compatibility.
- Model downloads are lazy through Hugging Face cache unless you run `--pull` or `--pull-all`.

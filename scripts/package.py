from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "scripts" / "pyinstaller_entry.py"

COMMON_HIDDEN_IMPORTS = [
    "qwen3_live_tts",
    "qwen3_live_tts.__main__",
    "readchar",
    "sounddevice",
    "soundfile",
    "huggingface_hub",
]

COMMON_COPY_METADATA = ["readchar"]

OPTIONAL_HIDDEN_IMPORTS = [
    "mlx",
    "mlx._reprlib_fix",
    "mlx_audio",
    "mlx_audio.tts.utils",
    "mlx_audio.stt.generate",
    "mlx_audio.tts.models.qwen3_tts",
    "mlx_audio.stt.models.parakeet",
    "faster_qwen3_tts",
    "nano_parakeet",
    "onnxruntime",
    "tokenizers",
    "torch",
    "torchaudio",
]

OPTIONAL_COLLECT_SUBMODULES = [
    "mlx",
    "mlx_audio.tts.models.qwen3_tts",
    "mlx_audio.stt.models.parakeet",
    "faster_qwen3_tts",
    "nano_parakeet",
    "onnxruntime",
]

OPTIONAL_COLLECT_DATA = [
    "mlx_audio",
    "misaki",
    "phonemizer",
    "espeakng_loader",
]


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def add_data_arg(source: Path, dest: str) -> str:
    return f"{source}{os.pathsep}{dest}"


def mlx_roots() -> list[Path]:
    spec = importlib.util.find_spec("mlx")
    if not spec:
        return []
    roots: list[Path] = []
    if spec.origin:
        roots.append(Path(spec.origin).parent)
    if spec.submodule_search_locations:
        roots.extend(Path(location) for location in spec.submodule_search_locations)
    return roots


def mlx_native_libraries() -> list[Path]:
    libraries: list[Path] = []
    for root in mlx_roots():
        lib_dir = root / "lib"
        if not lib_dir.exists():
            continue
        for pattern in ("*.dylib", "*.so", "*.dll"):
            libraries.extend(sorted(lib_dir.glob(pattern)))
    return libraries


def mlx_data_files() -> list[Path]:
    data_files: list[Path] = []
    for root in mlx_roots():
        lib_dir = root / "lib"
        if lib_dir.exists():
            data_files.extend(sorted(lib_dir.glob("*.metallib")))
    return data_files


def build_command(name: str, onefile: bool, clean: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--name",
        name,
        "--console",
        "--noconfirm",
    ]
    if clean:
        command.append("--clean")
    command.append("--onefile" if onefile else "--onedir")

    voices_json = ROOT / "voices.json"
    if voices_json.exists():
        command.extend(["--add-data", add_data_arg(voices_json, ".")])

    voices_dir = ROOT / "voices"
    if voices_dir.exists():
        command.extend(["--add-data", add_data_arg(voices_dir, "voices")])

    for library in mlx_native_libraries():
        command.extend(["--add-binary", add_data_arg(library, ".")])
    for data_file in mlx_data_files():
        command.extend(["--add-data", add_data_arg(data_file, ".")])

    for module in COMMON_HIDDEN_IMPORTS:
        command.extend(["--hidden-import", module])

    for package in COMMON_COPY_METADATA:
        command.extend(["--copy-metadata", package])

    for module in OPTIONAL_HIDDEN_IMPORTS:
        if module_available(module):
            command.extend(["--hidden-import", module])

    for module in OPTIONAL_COLLECT_SUBMODULES:
        if module_available(module):
            command.extend(["--collect-submodules", module])

    for module in OPTIONAL_COLLECT_DATA:
        if module_available(module):
            command.extend(["--collect-data", module])

    command.append(str(ENTRYPOINT))
    return command


def print_next_steps(name: str, onefile: bool) -> None:
    executable = f"{name}.exe" if platform.system() == "Windows" else name
    path = ROOT / "dist" / executable if onefile else ROOT / "dist" / name / executable
    print(f"\nBuilt CLI: {path}")
    print("Models are not bundled. They will download lazily into the Hugging Face cache.")
    if platform.system() == "Darwin":
        print("Optional local install:")
        print(f"  mkdir -p ~/.local/bin && ln -sf {path} ~/.local/bin/{name}")
    elif platform.system() == "Windows":
        print("Optional local install: add this directory to PATH:")
        print(f"  {path.parent}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a platform-local qtts CLI bundle with PyInstaller")
    parser.add_argument("--name", default="qtts", help="Executable name")
    parser.add_argument(
        "--onefile", action="store_true", help="Build a single executable. Slower startup; onedir is safer"
    )
    parser.add_argument("--no-clean", action="store_true", help="Skip PyInstaller clean build")
    parser.add_argument("--dry-run", action="store_true", help="Print the PyInstaller command without running it")
    args = parser.parse_args(argv)

    if not ENTRYPOINT.exists():
        raise SystemExit(f"Missing entrypoint: {ENTRYPOINT}")
    if not args.dry_run and shutil.which("pyinstaller") is None and not module_available("PyInstaller"):
        raise SystemExit("PyInstaller is not installed. Run via: uv run --with pyinstaller python scripts/package.py")

    command = build_command(name=args.name, onefile=args.onefile, clean=not args.no_clean)
    print("+ " + " ".join(command))
    if args.dry_run:
        return 0

    subprocess.run(command, cwd=ROOT, check=True)
    print_next_steps(args.name, args.onefile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

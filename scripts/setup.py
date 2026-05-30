from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys

TARGETS = {
    "macos": (("uv", "sync", "--extra", "macos", "--group", "dev"),),
    "windows-nvidia": (
        ("uv", "sync", "--extra", "windows", "--extra", "stt-nano", "--group", "dev"),
        (
            "uv",
            "pip",
            "install",
            "torch",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ),
    ),
    "windows-directml": (("uv", "sync", "--extra", "onnx-directml", "--extra", "stt-nano", "--group", "dev"),),
    "windows-openvino": (("uv", "sync", "--extra", "onnx-openvino", "--extra", "stt-nano", "--group", "dev"),),
    "cpu": (("uv", "sync", "--extra", "onnx-cpu", "--extra", "stt-nano", "--group", "dev"),),
}


def detect_target() -> str:
    override = os.environ.get("QTTS_TARGET", "").strip().lower()
    if override:
        if override not in TARGETS:
            raise SystemExit(f"Unknown QTTS_TARGET={override!r}. Choose one of: {', '.join(TARGETS)}")
        return override

    system = platform.system()
    if system == "Darwin":
        return "macos"
    if system == "Windows":
        return "windows-nvidia" if shutil.which("nvidia-smi") else "windows-directml"
    raise SystemExit("Unsupported OS for automatic setup. Use --target cpu for experiments.")


def run(command: tuple[str, ...], *, dry_run: bool) -> None:
    print("+ " + " ".join(command), file=sys.stderr)
    if not dry_run:
        subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install qtts dependencies for the current machine")
    parser.add_argument("--target", choices=sorted(TARGETS), help="Force a platform setup instead of auto-detecting")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = parser.parse_args(argv)

    target = args.target or detect_target()
    print(f"Selected setup: {target}", file=sys.stderr)
    for command in TARGETS[target]:
        run(command, dry_run=args.dry_run)

    print("\nNext:", file=sys.stderr)
    print("  mise run smoke", file=sys.stderr)
    print("  uv run qtts listen", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

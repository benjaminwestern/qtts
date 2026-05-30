from __future__ import annotations

import platform
import subprocess


def read_clipboard_text() -> str:
    system = platform.system()
    if system == "Darwin":
        commands = [["pbpaste"]]
    elif system == "Windows":
        commands = [["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"]]
    else:
        commands = [
            ["wl-paste", "-n"],
            ["xclip", "-selection", "clipboard", "-out"],
            ["xsel", "--clipboard", "--output"],
        ]

    last_error: Exception | None = None
    for command in commands:
        try:
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            return result.stdout.rstrip("\r\n")
        except Exception as exc:
            last_error = exc
    raise RuntimeError("Could not read clipboard on this platform") from last_error


def write_clipboard_text(text: str) -> None:
    system = platform.system()
    if system == "Darwin":
        commands = [["pbcopy"]]
    elif system == "Windows":
        commands = [["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"]]
    else:
        commands = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]

    last_error: Exception | None = None
    for command in commands:
        try:
            subprocess.run(command, input=text, check=True, capture_output=True, text=True)
            return
        except Exception as exc:
            last_error = exc
    raise RuntimeError("Could not write clipboard on this platform") from last_error

from __future__ import annotations

import argparse
import os
import platform
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def is_windows() -> bool:
    return platform.system() == "Windows"


def default_install_dir(name: str) -> Path:
    if is_windows():
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return base / "Programs" / name
    return Path.home() / ".local" / "share" / name / name


def default_bin_dir() -> Path:
    return Path.home() / ".local" / "bin"


def bundle_dir(name: str) -> Path:
    return ROOT / "dist" / name


def executable_name(name: str) -> str:
    return f"{name}.exe" if is_windows() else name


def executable_path(directory: Path, name: str) -> Path:
    return directory / executable_name(name)


def path_contains(directory: Path) -> bool:
    target = os.path.normcase(os.path.normpath(str(directory.expanduser().resolve())))
    for part in os.environ.get("PATH", "").split(os.pathsep):
        if not part:
            continue
        try:
            candidate = Path(os.path.expandvars(part)).expanduser().resolve()
        except Exception:
            candidate = Path(os.path.expandvars(part)).expanduser()
        if os.path.normcase(os.path.normpath(str(candidate))) == target:
            return True
    return False


def copy_bundle(source: Path, destination: Path, *, dry_run: bool) -> None:
    print(f"Copy {source} -> {destination}")
    if dry_run:
        return
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def install_unix_shim(installed_executable: Path, name: str, bin_dir: Path, *, dry_run: bool) -> Path:
    shim = bin_dir / name
    print(f"Link {shim} -> {installed_executable}")
    if dry_run:
        return shim
    bin_dir.mkdir(parents=True, exist_ok=True)
    if shim.exists() or shim.is_symlink():
        shim.unlink()
    shim.symlink_to(installed_executable)
    return shim


def update_windows_user_path(directory: Path, *, dry_run: bool) -> bool:
    if path_contains(directory):
        print(f"PATH already contains {directory}")
        return False
    print(f"Add to user PATH: {directory}")
    if dry_run:
        return True

    import winreg

    key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE)
    try:
        try:
            current, value_type = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, value_type = "", winreg.REG_EXPAND_SZ
        parts = [part for part in str(current).split(os.pathsep) if part]
        parts.append(str(directory))
        winreg.SetValueEx(key, "Path", 0, value_type, os.pathsep.join(parts))
    finally:
        winreg.CloseKey(key)
    return True


def shell_profile_path() -> Path:
    shell = os.environ.get("SHELL", "")
    if "zsh" in shell:
        return Path.home() / ".zshrc"
    if "bash" in shell:
        bash_profile = Path.home() / ".bash_profile"
        return bash_profile if bash_profile.exists() else Path.home() / ".bashrc"
    return Path.home() / ".profile"


def update_shell_profile(bin_dir: Path, *, dry_run: bool) -> bool:
    if path_contains(bin_dir):
        print(f"PATH already contains {bin_dir}")
        return False

    profile = shell_profile_path()
    bin_text = "$HOME/.local/bin" if bin_dir == default_bin_dir() else str(bin_dir)
    block = f'\n# qtts CLI\nexport PATH="{bin_text}:$PATH"\n'
    print(f"Add {bin_dir} to PATH in {profile}")
    if dry_run:
        return True

    profile.parent.mkdir(parents=True, exist_ok=True)
    existing = profile.read_text(encoding="utf-8") if profile.exists() else ""
    if str(bin_dir) not in existing and bin_text not in existing:
        profile.write_text(existing.rstrip() + block, encoding="utf-8")
    return True


def install_cli(
    *,
    name: str,
    install_dir: Path,
    bin_dir: Path,
    update_path: bool,
    dry_run: bool,
) -> Path:
    source = bundle_dir(name)
    source_executable = executable_path(source, name)
    if not source_executable.exists():
        raise SystemExit(f"Missing packaged executable: {source_executable}. Run: mise run package")

    copy_bundle(source, install_dir, dry_run=dry_run)
    installed_executable = executable_path(install_dir, name)

    if is_windows():
        if update_path:
            changed = update_windows_user_path(install_dir, dry_run=dry_run)
            if changed:
                print("Restart your terminal for the updated PATH to take effect.")
        return installed_executable

    shim = install_unix_shim(installed_executable, name, bin_dir, dry_run=dry_run)
    if update_path:
        changed = update_shell_profile(bin_dir, dry_run=dry_run)
        if changed:
            print("Restart your terminal, or run:")
            print(f'  export PATH="{bin_dir}:$PATH"')
    return shim


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the packaged qtts CLI onto the user PATH")
    parser.add_argument("--name", default="qtts", help="Executable/bundle name")
    parser.add_argument("--install-dir", type=Path, help="Install directory for the copied bundle")
    parser.add_argument("--bin-dir", type=Path, default=default_bin_dir(), help="Unix shim directory")
    parser.add_argument("--no-path", action="store_true", help="Do not update user PATH/profile")
    parser.add_argument("--dry-run", action="store_true", help="Print install actions without changing files")
    args = parser.parse_args(argv)

    install_dir = (args.install_dir or default_install_dir(args.name)).expanduser().resolve()
    bin_dir = args.bin_dir.expanduser().resolve()
    command_path = install_cli(
        name=args.name,
        install_dir=install_dir,
        bin_dir=bin_dir,
        update_path=not args.no_path,
        dry_run=args.dry_run,
    )
    print(f"Installed command: {command_path}")
    print("Try:")
    print(f"  {args.name} --help")
    print(f'  {args.name} say "Hello from qtts."')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

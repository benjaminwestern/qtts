from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .models import ModelManager, ModelSpec

VoiceMode = Literal["custom", "design", "clone"]
BUNDLED_DATA_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
BUNDLED_PROFILE_FILE = BUNDLED_DATA_DIR / "voices.json"


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    mode: VoiceMode
    model: ModelSpec
    description: str = ""
    speaker: str | None = None
    instruct: str | None = None
    ref_audio: Path | None = None
    ref_text: str | None = None


def load_voice_profile_file(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def qtts_config_dir() -> Path:
    return Path(os.environ.get("QTTS_CONFIG_DIR", Path.home() / ".config" / "qtts")).expanduser()


def qtts_voice_dir() -> Path:
    return qtts_config_dir() / "voices"


def _profile_map(raw: dict, file_stem: str) -> dict[str, dict]:
    if "mode" in raw:
        return {file_stem: raw}
    return raw


def _normalise_profile_paths(raw: dict[str, dict], base_dir: Path) -> dict[str, dict]:
    normalised: dict[str, dict] = {}
    for name, item in raw.items():
        profile = dict(item)
        for key in ("ref_audio", "ref_text_file"):
            if not profile.get(key):
                continue
            path = Path(str(profile[key])).expanduser()
            if not path.is_absolute():
                path = (base_dir / path).resolve()
            profile[key] = str(path)
        normalised[name] = profile
    return normalised


def _load_voice_profile_source(path: Path) -> dict[str, dict]:
    raw = load_voice_profile_file(path)
    return _normalise_profile_paths(_profile_map(raw, path.stem), path.parent)


def load_voice_profiles(extra_files: list[Path] | None = None) -> dict[str, dict]:
    profiles = _load_voice_profile_source(BUNDLED_PROFILE_FILE)

    voice_dir = qtts_voice_dir()
    if voice_dir.exists():
        for path in sorted(voice_dir.glob("*.json")):
            profiles.update(_load_voice_profile_source(path))

    for path in extra_files or []:
        resolved = path.expanduser().resolve()
        profiles.update(_load_voice_profile_source(resolved))

    return profiles


def seed_voice_profiles(name: str = "default", *, force: bool = False) -> Path:
    filename = name if name.endswith(".json") else f"{name}.json"
    if Path(filename).name != filename:
        raise ValueError("seed name must be a simple file name, not a path")

    voice_dir = qtts_voice_dir()
    voice_dir.mkdir(parents=True, exist_ok=True)
    target = voice_dir / filename
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists. Use --force to overwrite it.")

    bundled_voice_dir = BUNDLED_PROFILE_FILE.parent / "voices"
    target_voice_dir = qtts_config_dir() / "assets" / "voices"
    if bundled_voice_dir.exists():
        target_voice_dir.mkdir(parents=True, exist_ok=True)
        for source in bundled_voice_dir.iterdir():
            if source.is_file():
                shutil.copy2(source, target_voice_dir / source.name)

    source_profiles = load_voice_profile_file(BUNDLED_PROFILE_FILE)
    seeded = _normalise_profile_paths(source_profiles, BUNDLED_PROFILE_FILE.parent)
    for item in seeded.values():
        for key in ("ref_audio", "ref_text_file"):
            if not item.get(key):
                continue
            path = Path(str(item[key]))
            try:
                relative = path.relative_to(bundled_voice_dir.resolve())
            except ValueError:
                continue
            item[key] = str((target_voice_dir / relative).resolve())
    target.write_text(json.dumps(seeded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def list_voice_profiles(raw: dict[str, dict]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for name, item in sorted(raw.items()):
        rows.append((name, str(item.get("mode", "unknown")), str(item.get("description", ""))))
    return rows


def resolve_voice_profile(
    name: str,
    raw: dict[str, dict],
    base_dir: Path,
    model_manager: ModelManager,
    *,
    model_override: str | None = None,
    instruct_override: str | None = None,
    speaker_override: str | None = None,
    ref_audio_override: str | None = None,
    ref_text_override: str | None = None,
    ref_text_file_override: str | None = None,
) -> VoiceProfile:
    if name not in raw:
        raise ValueError(f"Unknown voice profile {name!r}")

    item = dict(raw[name])
    if instruct_override:
        item["mode"] = "design"
        item["instruct"] = instruct_override
        item.setdefault("model", "voice-design-1.7b")
    if speaker_override:
        item["mode"] = "custom"
        item["speaker"] = speaker_override
        item.setdefault("model", "custom-1.7b")
    if ref_audio_override:
        item["mode"] = "clone"
        item["ref_audio"] = ref_audio_override
        item.setdefault("model", "base-0.6b")
    if ref_text_override:
        item["ref_text"] = ref_text_override
    if ref_text_file_override:
        item["ref_text_file"] = ref_text_file_override
    if model_override:
        item["model"] = model_override

    mode = str(item.get("mode", "custom"))
    if mode not in ("custom", "design", "clone"):
        raise ValueError(f"Unsupported voice mode {mode!r}")

    ref_audio: Path | None = None
    ref_text: str | None = item.get("ref_text")
    if item.get("ref_audio"):
        p = Path(str(item["ref_audio"])).expanduser()
        ref_audio = p if p.is_absolute() else base_dir / p
    if item.get("ref_text_file") and not ref_text:
        p = Path(str(item["ref_text_file"])).expanduser()
        p = p if p.is_absolute() else base_dir / p
        ref_text = p.read_text(encoding="utf-8").strip()

    return VoiceProfile(
        name=name,
        mode=mode,  # type: ignore[arg-type]
        model=model_manager.resolve(str(item.get("model", "custom-1.7b"))),
        description=str(item.get("description", "")),
        speaker=item.get("speaker"),
        instruct=item.get("instruct"),
        ref_audio=ref_audio,
        ref_text=ref_text,
    )

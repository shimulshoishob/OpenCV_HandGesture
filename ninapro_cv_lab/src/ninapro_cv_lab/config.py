"""Typed configuration and Ninapro gesture profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


def project_root() -> Path:
    """Return the directory holding ``configs/`` (source checkout), else the CWD."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir() and (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


ROOT = project_root()
USER_SETTINGS = ROOT / "user_settings.yaml"
USER_PROFILES = ROOT / "user_profiles.yaml"


class PathsConfig(BaseModel):
    """Filesystem locations (relative paths resolve against the project root)."""

    sessions: str = "sessions"
    models: str = "models_store"
    exports: str = "exports"
    landmarker_task: str = "assets/hand_landmarker.task"

    def resolve(self, name: str) -> Path:
        path = Path(getattr(self, name)).expanduser()
        return path if path.is_absolute() else ROOT / path


class VisionConfig(BaseModel):
    num_hands: int = Field(1, ge=1, le=2)
    detection_confidence: float = Field(0.5, ge=0, le=1)
    presence_confidence: float = Field(0.5, ge=0, le=1)
    tracking_confidence: float = Field(0.5, ge=0, le=1)
    input_width: int = 640
    input_height: int = 480
    delegate: Literal["cpu", "gpu"] = "cpu"


class SmoothingConfig(BaseModel):
    enabled: bool = True
    method: Literal["ema", "majority", "hysteresis"] = "ema"
    ema_alpha: float = Field(0.55, gt=0, le=1)
    window: int = Field(5, ge=1, le=60)
    hold_frames: int = Field(3, ge=1, le=60)
    confidence_threshold: float = Field(0.55, ge=0, le=1)


class StreamingConfig(BaseModel):
    udp_enabled: bool = False
    udp_host: str = "127.0.0.1"
    udp_port: int = 5005
    ws_enabled: bool = False
    ws_host: str = "127.0.0.1"
    ws_port: int = 8765
    osc_enabled: bool = False
    osc_host: str = "127.0.0.1"
    osc_port: int = 9000
    lsl_enabled: bool = False
    lsl_name: str = "NinaproCV"


class RecordingConfig(BaseModel):
    save_video: bool = True
    lossless_video: bool = False
    also_csv: bool = False


class UIConfig(BaseModel):
    show_skeleton: bool = True
    show_bbox: bool = True
    show_angles: bool = False
    top_k: int = Field(5, ge=1, le=12)
    font_scale: float = Field(1.0, ge=0.8, le=1.5)
    accent: str = "#4cc2ff"


class StreamPreset(BaseModel):
    name: str
    url: str


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    smoothing: SmoothingConfig = Field(default_factory=SmoothingConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    profile: str = "quick"
    model: str = "demo"
    provider: str = "auto"
    server_port: int = 8443
    server_https: bool = True
    stream_presets: list[StreamPreset] = Field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        """Load defaults, then overlay the user's saved settings."""
        data: dict = {}
        sources = [path] if path else [ROOT / "configs" / "app_defaults.yaml", USER_SETTINGS]
        for source in sources:
            if source and Path(source).exists():
                _deep_update(data, yaml.safe_load(Path(source).read_text()) or {})
        return cls.model_validate(data)

    def save(self, path: Path = USER_SETTINGS) -> None:
        path.write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))


def _deep_update(base: dict, new: dict) -> None:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


class Gesture(BaseModel):
    """One class in a profile. ``id`` is the Ninapro label under the profile's numbering."""

    key: str
    id: int
    name: str
    exercise: str = "-"


class Profile(BaseModel):
    key: str
    title: str
    description: str = ""
    gestures: list[Gesture]

    @property
    def names(self) -> list[str]:
        return [g.name for g in self.gestures]

    def index_of_id(self, gesture_id: int) -> int | None:
        return next((i for i, g in enumerate(self.gestures) if g.id == gesture_id), None)

    def index_of_key(self, key: str) -> int | None:
        return next((i for i, g in enumerate(self.gestures) if g.key == key), None)


class ProfileLibrary:
    """Gesture catalog plus named profiles loaded from YAML.

    Ninapro numbers the same movement differently per database, so every profile
    names a ``numbering`` scheme that maps exercise-local numbers to label IDs.
    """

    def __init__(self, path: Path | None = None, user_path: Path | None = USER_PROFILES) -> None:
        data = yaml.safe_load((path or ROOT / "configs" / "ninapro_profiles.yaml").read_text())
        self.numbering: dict[str, dict[str, int]] = data["numbering"]
        self.catalog: dict[str, dict] = {}
        for exercise, items in data["catalog"].items():
            for number, (key, name) in enumerate(items, start=1):
                self.catalog[key] = {"name": name, "exercise": exercise, "number": number}
        self._specs: dict[str, dict] = dict(data["profiles"])
        self.user_path = user_path
        if user_path and user_path.exists():
            self._specs.update(yaml.safe_load(user_path.read_text()) or {})

    def keys(self) -> list[str]:
        return list(self._specs)

    def title(self, key: str) -> str:
        return self._specs[key]["title"]

    def get(self, key: str) -> Profile:
        spec = self._specs[key]
        offsets = self.numbering[spec.get("numbering", "db2")]
        wanted: list[str] = []
        for exercise in spec.get("exercises", []):
            wanted += [k for k, v in self.catalog.items() if v["exercise"] == exercise]
        wanted += spec.get("gestures", [])
        gestures = [Gesture(key="rest", id=0, name="Rest")]
        for gkey in dict.fromkeys(wanted):
            if gkey == "rest":
                continue
            item = self.catalog[gkey]
            if item["exercise"] not in offsets:
                raise ValueError(
                    f"Profile '{key}': exercise {item['exercise']} is not part of "
                    f"'{spec.get('numbering', 'db2')}' numbering"
                )
            gestures.append(Gesture(
                key=gkey,
                id=offsets[item["exercise"]] + item["number"],
                name=item["name"],
                exercise=item["exercise"],
            ))
        gestures.sort(key=lambda g: g.id)
        return Profile(key=key, title=spec["title"], description=spec.get("description", ""), gestures=gestures)

    def save_custom(self, key: str, title: str, gesture_keys: list[str], numbering: str = "db1") -> None:
        """Persist a user-built profile (DB1 numbering covers exercises A, B and C)."""
        assert self.user_path is not None
        current = yaml.safe_load(self.user_path.read_text()) if self.user_path.exists() else {}
        current = current or {}
        current[key] = {"title": title, "numbering": numbering, "gestures": gesture_keys}
        self.user_path.write_text(yaml.safe_dump(current, sort_keys=False))
        self._specs[key] = current[key]

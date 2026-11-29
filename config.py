"""Load, validate and save settings (config.json)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from actions import ACTIONS, NO_ACTION, allowed_for
from gesture_logic import TRIGGERS


RECOGNIZERS = {
    "model": "MediaPipe model, finger rules as backup (recommended)",
    "landmarks": "Finger rules only (upright hand)",
}
DEFAULT_MAPPINGS = {
    "open_palm": "effect:fire_off",
    "fist": "effect:fire_on",
    "peace": "keys:ctrl+shift+m",
    "point": "keys:ctrl+alt+p",
    "thumbs_up": "browser:open",
    "thumbs_down": "browser:close",
    "i_love_you": NO_ACTION,
    "wave": "effect:shake",
}
# Slider ranges for the avatar: (lowest, highest).
AVATAR_EXPRESSION_RANGE = (0.0, 2.0)
AVATAR_HEAD_RANGE = (0.0, 1.5)
MAX_DEVICE_NAME = 200


def _number_in(value, bounds: tuple[float, float]) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and bounds[0] <= value <= bounds[1]
    )


@dataclass
class Settings:
    camera_index: int = 0
    camera_name: str = ""  # finds the camera again if Windows renumbers it
    recognizer: str = "model"
    min_score: float = 0.5
    mappings: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MAPPINGS))
    avatar_expression: float = 0.6
    avatar_head: float = 0.8
    avatar_separate: bool = True  # keep the picture's background still
    virtual_camera: str = ""  # name of the virtual camera to send the avatar to

    def to_json(self) -> dict:
        return {
            "camera_index": self.camera_index,
            "camera_name": self.camera_name,
            "recognizer": self.recognizer,
            "min_score": self.min_score,
            "mappings": dict(self.mappings),
            "avatar_expression": self.avatar_expression,
            "avatar_head": self.avatar_head,
            "avatar_separate": self.avatar_separate,
            "virtual_camera": self.virtual_camera,
        }


def load_settings(path: Path) -> tuple[Settings, list[str]]:
    """Returns the settings plus warnings for anything that was ignored."""
    settings = Settings()
    if not path.exists():
        return settings, []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return settings, [f"Could not read {path.name} ({exc}). Using defaults."]
    if not isinstance(data, dict):
        return settings, [f"{path.name} is not a JSON object. Using defaults."]

    warnings: list[str] = []
    camera_index = data.get("camera_index", settings.camera_index)
    if isinstance(camera_index, int) and not isinstance(camera_index, bool) and camera_index >= 0:
        settings.camera_index = camera_index
    else:
        warnings.append("Ignored camera_index: it must be a whole number, 0 or more.")

    for key in ("camera_name", "virtual_camera"):
        value = data.get(key, getattr(settings, key))
        if isinstance(value, str) and len(value) <= MAX_DEVICE_NAME:
            setattr(settings, key, value)
        else:
            warnings.append(f"Ignored {key}: it must be a device name.")

    recognizer = data.get("recognizer", settings.recognizer)
    if recognizer in RECOGNIZERS:
        settings.recognizer = recognizer
    else:
        warnings.append(f"Ignored unknown recognizer {recognizer!r}.")

    min_score = data.get("min_score", settings.min_score)
    if _number_in(min_score, (0, 1)):
        settings.min_score = float(min_score)
    else:
        warnings.append("Ignored min_score: it must be between 0 and 1.")

    for key, bounds in (
        ("avatar_expression", AVATAR_EXPRESSION_RANGE),
        ("avatar_head", AVATAR_HEAD_RANGE),
    ):
        value = data.get(key, getattr(settings, key))
        if _number_in(value, bounds):
            setattr(settings, key, float(value))
        else:
            warnings.append(f"Ignored {key}: it must be between {bounds[0]:g} and {bounds[1]:g}.")

    separate = data.get("avatar_separate", settings.avatar_separate)
    if isinstance(separate, bool):
        settings.avatar_separate = separate
    else:
        warnings.append("Ignored avatar_separate: it must be true or false.")

    mappings = data.get("mappings", {})
    if not isinstance(mappings, dict):
        warnings.append("Ignored mappings: it must be an object.")
        mappings = {}
    for trigger, action_id in mappings.items():
        problem = mapping_problem(trigger, action_id)
        if problem:
            warnings.append(f"Ignored mapping {trigger!r}: {problem}")
        else:
            settings.mappings[trigger] = action_id
    return settings, warnings


def mapping_problem(trigger: str, action_id: str) -> str | None:
    if trigger not in TRIGGERS:
        return "unknown gesture."
    action = ACTIONS.get(action_id)
    if action is None:
        return f"unknown action {action_id!r}."
    if not allowed_for(trigger, action):
        return f"{action.label} can't be triggered by a wave."
    return None


def save_settings(settings: Settings, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(settings.to_json(), indent=2), encoding="utf-8")
    os.replace(temporary, path)

"""Everything a gesture can trigger. To add an action, add an entry to ACTIONS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import browsers
from gesture_logic import WAVE


GESTURE_HOLD_SECONDS = 0.6
DESTRUCTIVE_HOLD_SECONDS = 1.5

NONE = "none"  # does nothing
EFFECT = "effect"  # changes the preview only; always allowed
KEYS = "keys"  # presses keys in the focused app; needs actions turned on
SYSTEM = "system"  # affects other apps; needs actions turned on

NO_ACTION = "none"


def _press(keys: tuple[str, ...]) -> Callable[[], str]:
    def run() -> str:
        import pyautogui  # Imported lazily so tests don't need a display.

        pyautogui.hotkey(*keys)
        return f"Pressed {'+'.join(key.capitalize() for key in keys)}."

    return run


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    kind: str
    group: str
    run: Callable[[], str] | None = field(default=None, compare=False)
    effect: str | None = None
    destructive: bool = False

    @property
    def needs_arming(self) -> bool:
        return self.kind in (KEYS, SYSTEM)

    @property
    def hold_seconds(self) -> float:
        return DESTRUCTIVE_HOLD_SECONDS if self.destructive else GESTURE_HOLD_SECONDS


def _keys(*keys: str) -> Action:
    label = "+".join(key.capitalize() for key in keys)
    return Action(
        id="keys:" + "+".join(keys),
        label=f"Press {label}",
        kind=KEYS,
        group="Keyboard",
        run=_press(keys),
    )


_ALL = (
    Action(NO_ACTION, "No action", NONE, "General"),
    Action("effect:fire_on", "Start fire effect", EFFECT, "Preview effects", effect="fire_on"),
    Action("effect:fire_off", "Put out fire", EFFECT, "Preview effects", effect="fire_off"),
    Action("effect:shake", "Shake preview", EFFECT, "Preview effects", effect="shake"),
    _keys("space"),
    _keys("ctrl", "shift", "m"),
    _keys("ctrl", "alt", "p"),
    _keys("ctrl", "shift", "s"),
    _keys("alt", "tab"),
    Action(
        "browser:open",
        "Open a blank browser tab",
        SYSTEM,
        "Browsers",
        run=browsers.open_blank_tab,
    ),
    Action(
        "browser:close",
        "Close all browser windows",
        SYSTEM,
        "Browsers",
        run=browsers.close_browsers,
        destructive=True,
    ),
    Action(
        "browser:kill",
        "Force-kill all browsers",
        SYSTEM,
        "Browsers",
        run=browsers.kill_browsers,
        destructive=True,
    ),
)
ACTIONS: dict[str, Action] = {action.id: action for action in _ALL}


def get_action(action_id: str | None) -> Action:
    return ACTIONS.get(action_id or NO_ACTION, ACTIONS[NO_ACTION])


def allowed_for(trigger: str, action: Action) -> bool:
    """Waves have no hold time, so they can't trigger destructive actions."""
    return not (trigger == WAVE and action.destructive)

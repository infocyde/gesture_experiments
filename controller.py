"""Turns per-frame hand observations into actions. No camera or UI code."""

from __future__ import annotations

from dataclasses import dataclass

from actions import NONE, Action, allowed_for, get_action
from gesture_logic import TRIGGERS, WAVE, HoldTrigger, WaveDetector


ACTION_COOLDOWN_SECONDS = 1.0


@dataclass(frozen=True)
class Observation:
    """What the camera saw for the tracked (primary) hand in one frame."""

    gesture: str | None = None
    position: tuple[float, float] | None = None  # wrist, normalized 0..1
    hand_key: str | None = None  # e.g. "Left"/"Right"; a change resets waving


@dataclass(frozen=True)
class Outcome:
    trigger: str
    action: Action
    run: bool  # False when the action was blocked
    message: str


class GestureController:
    def __init__(
        self,
        mappings: dict[str, str],
        armed: bool = False,
        cooldown_seconds: float = ACTION_COOLDOWN_SECONDS,
    ) -> None:
        self.mappings = dict(mappings)
        self.armed = armed
        self.cooldown_seconds = cooldown_seconds
        self.hold = HoldTrigger(lambda gesture: self.action_for(gesture).hold_seconds)
        self.wave = WaveDetector()
        self.last_armed_run = float("-inf")
        self._hand_key: str | None = None

    def action_for(self, trigger: str) -> Action:
        action = get_action(self.mappings.get(trigger))
        return action if allowed_for(trigger, action) else get_action(None)

    def observe(self, observation: Observation, now: float) -> list[Outcome]:
        outcomes: list[Outcome] = []

        if observation.position is None or observation.hand_key != self._hand_key:
            self.wave.reset()
        self._hand_key = observation.hand_key
        if observation.position is not None and self.wave.update(
            observation.position[0], now
        ):
            outcomes.append(self._fire(WAVE, now))

        fired = self.hold.update(observation.gesture, now, observation.position)
        if fired is not None:
            outcomes.append(self._fire(fired, now))
        return outcomes

    def _fire(self, trigger: str, now: float) -> Outcome:
        action = self.action_for(trigger)
        name = TRIGGERS.get(trigger, trigger)
        if action.kind == NONE:
            return Outcome(trigger, action, False, f"{name}: no action assigned.")
        if action.needs_arming:
            if not self.armed:
                return Outcome(
                    trigger,
                    action,
                    False,
                    f"{name} seen. Turn on actions to {action.label[0].lower()}{action.label[1:]}.",
                )
            if now - self.last_armed_run < self.cooldown_seconds:
                return Outcome(
                    trigger, action, False, f"{name} ignored: wait a moment between actions."
                )
            self.last_armed_run = now
        return Outcome(trigger, action, True, f"{name}: {action.label}.")

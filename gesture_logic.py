"""Pure gesture logic: no camera, model or UI imports, so it is easy to test."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence


GESTURES = {
    "open_palm": "Open palm",
    "fist": "Fist",
    "peace": "Peace sign",
    "point": "Point",
    "thumbs_up": "Thumbs up",
    "thumbs_down": "Thumbs down",
    "i_love_you": "I love you",
}
WAVE = "wave"
TRIGGERS = {**GESTURES, WAVE: "Wave"}

# MediaPipe GestureRecognizer canned categories -> our gesture ids.
RECOGNIZER_CATEGORIES = {
    "Open_Palm": "open_palm",
    "Closed_Fist": "fist",
    "Victory": "peace",
    "Pointing_Up": "point",
    "Thumb_Up": "thumbs_up",
    "Thumb_Down": "thumbs_down",
    "ILoveYou": "i_love_you",
}


def gesture_from_category(name: str, score: float, min_score: float) -> str | None:
    """Map a GestureRecognizer category to a gesture id, ignoring low scores."""
    if score < min_score:
        return None
    return RECOGNIZER_CATEGORIES.get(name)


# Gestures the finger rules may fill in when the model is unsure. Only gestures
# the rules recognize from positive evidence (all four fingers clearly pointing
# up) belong here; rules like "no fingers up" also match many non-gestures.
RULE_FALLBACK_GESTURES = frozenset({"open_palm"})


def combine_readings(model_gesture: str | None, rule_gesture: str | None) -> str | None:
    """Trust the model; if it has no confident answer, use a reliable rule reading."""
    if model_gesture is not None:
        return model_gesture
    return rule_gesture if rule_gesture in RULE_FALLBACK_GESTURES else None


def _coord(point: object, axis: int) -> float:
    value = getattr(point, "xy"[axis], None)
    if value is not None:
        return float(value)
    if isinstance(point, (tuple, list)) and len(point) > axis:
        return float(point[axis])
    raise ValueError(f"Expected each landmark to have an {'xy'[axis]} coordinate.")


def classify_gesture(landmarks: Sequence[object]) -> str | None:
    """Rule-based fallback: classify a roughly upright hand from 21 landmarks.

    Only used when the "landmarks" recognizer is selected. It compares
    y-coordinates, so it is unreliable for tilted or sideways hands.
    """
    if len(landmarks) < 21:
        return None

    def x(index: int) -> float:
        return _coord(landmarks[index], 0)

    def y(index: int) -> float:
        return _coord(landmarks[index], 1)

    margin = 0.025
    finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
    fingers_up = tuple(y(tip) < y(pip) - margin for tip, pip in finger_pairs)
    thumb_up = y(4) < y(3) - margin

    palm_width = math.hypot(x(5) - x(17), y(5) - y(17))
    thumb_extended = palm_width > 0.02 and math.hypot(
        x(4) - x(2), y(4) - y(2)
    ) >= palm_width * 0.55
    if thumb_up and not any(fingers_up):
        return "thumbs_up"
    if y(4) > y(3) + margin and not any(fingers_up) and thumb_extended:
        return "thumbs_down"
    if all(fingers_up):
        return "open_palm"
    if fingers_up == (True, True, False, False):
        return "peace"
    if fingers_up == (True, False, False, False):
        return "point"
    if not any(fingers_up):
        return "fist"
    return None


def palm_size(landmarks: Sequence[object]) -> float:
    """Distance from the wrist to the middle-finger knuckle (bigger = closer)."""
    if len(landmarks) < 10:
        return 0.0
    return math.hypot(
        _coord(landmarks[9], 0) - _coord(landmarks[0], 0),
        _coord(landmarks[9], 1) - _coord(landmarks[0], 1),
    )


def select_primary_hand(hands: Sequence[Sequence[object]]) -> int | None:
    """Pick the hand to track: the one closest to the camera (largest palm)."""
    if not hands:
        return None
    return max(range(len(hands)), key=lambda index: palm_size(hands[index]))


class WaveDetector:
    """Detects side-to-side waving from one hand's x position over time.

    Feed it a single hand only; mixing positions from two hands looks like
    a large swing on every frame.
    """

    def __init__(
        self,
        min_half_swing: float = 0.12,
        required_reversals: int = 3,
        window_seconds: float = 1.5,
        cooldown_seconds: float = 1.5,
    ) -> None:
        self.min_half_swing = min_half_swing
        self.required_reversals = required_reversals
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self.reversal_times: deque[float] = deque()
        self.direction = 0
        self.extreme = 0.0
        self.last_trigger = float("-inf")

    def reset(self) -> None:
        self.reversal_times.clear()
        self.direction = 0
        self.extreme = 0.0

    def update(self, x: float, timestamp: float) -> bool:
        while (
            self.reversal_times
            and timestamp - self.reversal_times[0] > self.window_seconds
        ):
            self.reversal_times.popleft()

        if self.direction == 0:
            self.extreme = x
            self.direction = 1
            return False

        if self.direction > 0:
            if x > self.extreme:
                self.extreme = x
            elif self.extreme - x >= self.min_half_swing:
                self._record_reversal(x, timestamp, -1)
        else:
            if x < self.extreme:
                self.extreme = x
            elif x - self.extreme >= self.min_half_swing:
                self._record_reversal(x, timestamp, 1)

        if (
            len(self.reversal_times) >= self.required_reversals
            and timestamp - self.last_trigger >= self.cooldown_seconds
        ):
            self.last_trigger = timestamp
            self.reversal_times.clear()
            return True
        return False

    def _record_reversal(self, x: float, timestamp: float, direction: int) -> None:
        self.reversal_times.append(timestamp)
        self.direction = direction
        self.extreme = x


_UNSET = object()


class HoldTrigger:
    """Fires once when the same gesture is held steadily for its hold time.

    - A different reading shorter than ``grace_seconds`` (one misread frame)
      does not restart the hold.
    - Moving the hand more than ``max_drift`` restarts the hold, so waving an
      open palm does not also count as holding it.
    - After firing, the gesture must be released before it can fire again.
    """

    def __init__(
        self,
        hold_seconds: Callable[[str], float],
        grace_seconds: float = 0.3,
        max_drift: float = 0.06,
    ) -> None:
        self.hold_seconds = hold_seconds
        self.grace_seconds = grace_seconds
        self.max_drift = max_drift
        self.reset()

    def reset(self) -> None:
        self.candidate: str | None = None
        self.since = 0.0
        self.last_seen = float("-inf")
        self.anchor: tuple[float, float] | None = None
        self.fired = False
        self._pending: object = _UNSET
        self._pending_since = 0.0
        self._pending_position: tuple[float, float] | None = None

    def update(
        self,
        gesture: str | None,
        now: float,
        position: tuple[float, float] | None = None,
    ) -> str | None:
        """Record this frame's reading. Returns the gesture id when it fires."""
        if gesture == self.candidate:
            self.last_seen = now
            self._pending = _UNSET
            if gesture is not None and position is not None:
                if self.anchor is None:
                    self.anchor = position
                elif math.dist(position, self.anchor) > self.max_drift:
                    self.since = now
                    self.anchor = position
        else:
            if self._pending is _UNSET or gesture != self._pending:
                self._pending = gesture
                self._pending_since = now
                self._pending_position = position
            if now - self.last_seen > self.grace_seconds:
                self.candidate = gesture
                self.since = self._pending_since
                self.anchor = self._pending_position
                self.last_seen = now
                self.fired = False
                self._pending = _UNSET

        if self.candidate is None or self.fired:
            return None
        if now - self.since >= self.hold_seconds(self.candidate):
            self.fired = True
            return self.candidate
        return None

    def progress(self, now: float) -> float:
        """How far through the hold the current gesture is, from 0.0 to 1.0."""
        if self.candidate is None:
            return 0.0
        if self.fired:
            return 1.0
        hold = self.hold_seconds(self.candidate)
        if hold <= 0:
            return 1.0
        return min(1.0, max(0.0, (now - self.since) / hold))

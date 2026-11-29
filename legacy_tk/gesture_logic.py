import math
from collections import deque
from collections.abc import Sequence


GESTURES = {
    "open_palm": "Open palm",
    "fist": "Fist",
    "peace": "Peace sign",
    "point": "Point",
    "thumbs_up": "Thumbs up",
}
FUN_GESTURES = {"thumbs_down": "Thumbs down"}


def classify_gesture(landmarks: Sequence[object]) -> str | None:
    """Classify a roughly upright hand from MediaPipe's 21 landmarks."""
    if len(landmarks) < 21:
        return None

    def y(index: int) -> float:
        point = landmarks[index]
        coordinate = getattr(point, "y", None)
        if coordinate is not None:
            return float(coordinate)
        if isinstance(point, (tuple, list)) and len(point) > 1:
            return float(point[1])
        raise ValueError("Expected each landmark to have a y coordinate.")

    def x(index: int) -> float:
        point = landmarks[index]
        coordinate = getattr(point, "x", None)
        if coordinate is not None:
            return float(coordinate)
        if isinstance(point, (tuple, list)) and point:
            return float(point[0])
        raise ValueError("Expected each landmark to have an x coordinate.")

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
    if (
        y(4) > y(3) + margin
        and not any(fingers_up)
        and thumb_extended
    ):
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


class WaveDetector:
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

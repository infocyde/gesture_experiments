import unittest
from types import SimpleNamespace

from gesture_logic import (
    HoldTrigger,
    WaveDetector,
    classify_gesture,
    combine_readings,
    gesture_from_category,
    select_primary_hand,
)


def make_hand(up_fingers=(), thumb_up=False):
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        landmarks[pip].y = 0.4
        landmarks[tip].y = 0.25 if tip in up_fingers else 0.65
    landmarks[3].y = 0.4
    landmarks[4].y = 0.25 if thumb_up else 0.65
    return landmarks


def sized_hand(x, size):
    """A hand whose wrist is at (x, 0.8) with a palm of the given size."""
    hand = [SimpleNamespace(x=x, y=0.8) for _ in range(21)]
    hand[9] = SimpleNamespace(x=x, y=0.8 - size)
    return hand


class ClassifyGestureTests(unittest.TestCase):
    def test_recognizes_supported_gestures(self):
        cases = (
            (make_hand((8, 12, 16, 20)), "open_palm"),
            (make_hand(), "fist"),
            (make_hand((8, 12)), "peace"),
            (make_hand((8,)), "point"),
            (make_hand(thumb_up=True), "thumbs_up"),
        )
        for landmarks, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(classify_gesture(landmarks), expected)

    def test_returns_none_for_unsupported_or_incomplete_landmarks(self):
        self.assertIsNone(classify_gesture(make_hand((8, 16))))
        self.assertIsNone(classify_gesture([SimpleNamespace(x=0.5, y=0.5)] * 20))

    def test_recognizes_thumbs_down_but_not_a_closed_fist(self):
        landmarks = make_hand()
        landmarks[5].x = 0.35
        landmarks[17].x = 0.65
        landmarks[2].x, landmarks[2].y = 0.5, 0.4
        landmarks[3].x, landmarks[3].y = 0.5, 0.52
        landmarks[4].x, landmarks[4].y = 0.5, 0.78
        self.assertEqual(classify_gesture(landmarks), "thumbs_down")
        self.assertEqual(classify_gesture(make_hand()), "fist")

    def test_accepts_tuple_landmarks(self):
        hand = [(point.x, point.y) for point in make_hand((8, 12, 16, 20))]
        self.assertEqual(classify_gesture(hand), "open_palm")


class RecognizerCategoryTests(unittest.TestCase):
    def test_maps_canned_categories(self):
        self.assertEqual(gesture_from_category("Thumb_Down", 0.9, 0.6), "thumbs_down")
        self.assertEqual(gesture_from_category("Victory", 0.9, 0.6), "peace")
        self.assertEqual(gesture_from_category("ILoveYou", 0.9, 0.6), "i_love_you")

    def test_model_reading_wins(self):
        self.assertEqual(combine_readings("fist", "open_palm"), "fist")

    def test_rules_fill_in_an_open_palm_when_the_model_is_unsure(self):
        self.assertEqual(combine_readings(None, "open_palm"), "open_palm")

    def test_rules_do_not_fill_in_unreliable_gestures(self):
        for rule_gesture in ("fist", "thumbs_down", "thumbs_up", "peace", "point", None):
            with self.subTest(rule_gesture=rule_gesture):
                self.assertIsNone(combine_readings(None, rule_gesture))

    def test_ignores_none_category_and_low_scores(self):
        self.assertIsNone(gesture_from_category("None", 0.99, 0.6))
        self.assertIsNone(gesture_from_category("Thumb_Down", 0.59, 0.6))


class PrimaryHandTests(unittest.TestCase):
    def test_picks_the_largest_hand(self):
        hands = [sized_hand(0.3, 0.10), sized_hand(0.7, 0.20)]
        self.assertEqual(select_primary_hand(hands), 1)

    def test_no_hands(self):
        self.assertIsNone(select_primary_hand([]))


class WaveDetectorTests(unittest.TestCase):
    def test_triggers_after_repeated_side_to_side_motion(self):
        detector = WaveDetector()
        detected = [
            detector.update(position, step * 0.2)
            for step, position in enumerate((0.5, 0.25, 0.75, 0.25))
        ]
        self.assertEqual(detected, [False, False, False, True])

    def test_ignores_small_motion_and_resets_tracking(self):
        detector = WaveDetector()
        for step, position in enumerate((0.5, 0.54, 0.48, 0.53, 0.49)):
            self.assertFalse(detector.update(position, step * 0.2))
        detector.reset()
        self.assertFalse(detector.update(0.7, 2.0))


class HoldTriggerTests(unittest.TestCase):
    def make(self, hold=0.6):
        return HoldTrigger(lambda gesture: hold)

    def feed(self, trigger, gesture, start, end, step=0.03, position=(0.5, 0.5)):
        fired = []
        now = start
        while now <= end + 1e-9:
            result = trigger.update(gesture, now, position)
            if result:
                fired.append((result, round(now, 2)))
            now += step
        return fired

    def test_fires_once_after_the_hold_time(self):
        trigger = self.make()
        fired = self.feed(trigger, "fist", 0.0, 2.0)
        self.assertEqual(len(fired), 1)
        self.assertGreaterEqual(fired[0][1], 0.6)
        self.assertLess(fired[0][1], 0.7)

    def test_needs_release_before_firing_again(self):
        trigger = self.make()
        self.feed(trigger, "fist", 0.0, 1.0)
        self.feed(trigger, None, 1.03, 1.5)
        self.assertEqual(len(self.feed(trigger, "fist", 1.53, 2.5)), 1)

    def test_one_misread_frame_does_not_restart_the_hold(self):
        trigger = self.make()
        self.feed(trigger, "fist", 0.0, 0.4)
        trigger.update(None, 0.43, (0.5, 0.5))
        fired = self.feed(trigger, "fist", 0.46, 1.0)
        self.assertEqual(len(fired), 1)
        self.assertLess(fired[0][1], 0.7)

    def test_short_dropouts_do_not_restart_the_hold(self):
        trigger = self.make()
        self.feed(trigger, "open_palm", 0.0, 0.2)
        self.feed(trigger, None, 0.23, 0.45)  # about 0.25 s of "unsure"
        fired = self.feed(trigger, "open_palm", 0.48, 1.0)
        self.assertEqual(len(fired), 1)
        self.assertLess(fired[0][1], 0.7)

    def test_moving_the_hand_restarts_the_hold(self):
        trigger = self.make()
        fired = []
        for step in range(60):  # 1.8 s of an open palm sweeping side to side
            now = step * 0.03
            x = 0.2 + 0.6 * ((step // 10) % 2)
            if trigger.update("open_palm", now, (x, 0.5)):
                fired.append(now)
        self.assertEqual(fired, [])

    def test_hold_time_depends_on_the_gesture(self):
        trigger = HoldTrigger(lambda gesture: 1.5 if gesture == "thumbs_down" else 0.6)
        self.assertEqual(self.feed(trigger, "thumbs_down", 0.0, 1.4), [])
        self.assertEqual(len(self.feed(trigger, "thumbs_down", 1.43, 1.6)), 1)

    def test_progress(self):
        trigger = self.make(hold=1.0)
        trigger.update("fist", 0.0)
        trigger.update("fist", 0.5)
        self.assertAlmostEqual(trigger.progress(0.5), 0.5)
        trigger.update("fist", 1.0)
        self.assertEqual(trigger.progress(1.2), 1.0)
        trigger.reset()
        self.assertEqual(trigger.progress(2.0), 0.0)


if __name__ == "__main__":
    unittest.main()

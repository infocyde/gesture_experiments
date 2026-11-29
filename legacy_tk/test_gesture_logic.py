import unittest
from types import SimpleNamespace
from unittest.mock import patch

from main import GestureUtility, _kill_browser_processes, _open_default_browser
from gesture_logic import WaveDetector, classify_gesture


def make_hand(up_fingers=(), thumb_up=False):
    landmarks = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(21)]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        landmarks[pip].y = 0.4
        landmarks[tip].y = 0.25 if tip in up_fingers else 0.65
    landmarks[3].y = 0.4
    landmarks[4].y = 0.25 if thumb_up else 0.65
    return landmarks


class FakeVariable:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class GestureLogicTests(unittest.TestCase):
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
        self.assertIsNone(classify_gesture([SimpleNamespace(y=0.5)] * 20))

    def test_recognizes_thumbs_down_but_not_a_closed_fist(self):
        landmarks = make_hand()
        landmarks[5].x = 0.35
        landmarks[17].x = 0.65
        landmarks[2].x = 0.5
        landmarks[2].y = 0.4
        landmarks[3].x = 0.5
        landmarks[3].y = 0.52
        landmarks[4].x = 0.5
        landmarks[4].y = 0.78
        self.assertEqual(classify_gesture(landmarks), "thumbs_down")
        self.assertEqual(classify_gesture(make_hand()), "fist")

    def test_zero_gesture_is_no_longer_a_browser_trigger(self):
        landmarks = make_hand((12, 16, 20))
        landmarks[5].x = 0.3
        landmarks[17].x = 0.7
        landmarks[6].y = 0.2
        landmarks[8].y = 0.34
        landmarks[4].y = 0.34
        landmarks[3].y = 0.4
        self.assertIsNone(classify_gesture(landmarks))

    def test_wave_detector_triggers_after_repeated_side_to_side_motion(self):
        detector = WaveDetector()
        positions = (0.5, 0.25, 0.75, 0.25)
        detected = [
            detector.update(position, timestamp * 0.2)
            for timestamp, position in enumerate(positions)
        ]
        self.assertEqual(detected, [False, False, False, True])

    def test_wave_detector_ignores_small_motion_and_resets_tracking(self):
        detector = WaveDetector()
        for timestamp, position in enumerate((0.5, 0.54, 0.48, 0.53, 0.49)):
            self.assertFalse(detector.update(position, timestamp * 0.2))
        detector.reset()
        self.assertFalse(detector.update(0.7, 2.0))

    def test_fun_mode_fist_lights_fire_and_open_palm_extinguishes_it(self):
        utility = object.__new__(GestureUtility)
        utility.fun_mode_var = FakeVariable(True)
        utility.fun_candidate = None
        utility.fun_candidate_since = 0.0
        utility.fun_gesture_fired = False
        utility.fire_active = False
        utility.shake_started = float("-inf")
        utility.status_var = FakeVariable("")

        utility._update_fun_mode("fist", False, 1.0)
        utility._update_fun_mode("fist", False, 1.7)
        self.assertTrue(utility.fire_active)

        utility._update_fun_mode("open_palm", False, 1.8)
        utility._update_fun_mode("open_palm", False, 2.5)
        self.assertFalse(utility.fire_active)

    def test_fun_mode_wave_starts_preview_shake(self):
        utility = object.__new__(GestureUtility)
        utility.fun_mode_var = FakeVariable(True)
        utility.fun_candidate = None
        utility.fun_candidate_since = 0.0
        utility.fun_gesture_fired = False
        utility.fire_active = False
        utility.shake_started = float("-inf")
        utility.status_var = FakeVariable("")

        utility._update_fun_mode(None, True, 3.0)
        self.assertEqual(utility.shake_started, 3.0)

    @patch("main.webbrowser.open", return_value=True)
    def test_fun_mode_thumbs_up_opens_one_blank_browser_tab(self, open_browser):
        utility = object.__new__(GestureUtility)
        utility.fun_mode_var = FakeVariable(True)
        utility.fun_candidate = None
        utility.fun_candidate_since = 0.0
        utility.fun_gesture_fired = False
        utility.fire_active = False
        utility.shake_started = float("-inf")
        utility.status_var = FakeVariable("")

        utility._update_fun_mode("thumbs_up", False, 1.0)
        utility._update_fun_mode("thumbs_up", False, 1.7)
        utility._update_fun_mode("thumbs_up", False, 2.0)

        open_browser.assert_called_once_with("about:blank", new=2, autoraise=True)

    @patch("main._kill_browser_processes", return_value=(2, 2, []))
    def test_fun_mode_thumbs_down_kills_browser_processes_once(self, kill_browsers):
        utility = object.__new__(GestureUtility)
        utility.fun_mode_var = FakeVariable(True)
        utility.fun_candidate = None
        utility.fun_candidate_since = 0.0
        utility.fun_gesture_fired = False
        utility.fire_active = False
        utility.shake_started = float("-inf")
        utility.status_var = FakeVariable("")

        utility._update_fun_mode("thumbs_down", False, 1.0)
        utility._update_fun_mode("thumbs_down", False, 1.7)
        utility._update_fun_mode("thumbs_down", False, 2.0)

        kill_browsers.assert_called_once_with()
        self.assertIn("2 browser process(es)", utility.status_var.get())

    @patch("main.subprocess.run")
    def test_browser_process_closer_uses_specific_pids(self, run):
        run.return_value.returncode = 0
        run.return_value.stdout = '{"found":2,"killed":[123,456],"failed":[]}'
        run.return_value.stderr = ""

        self.assertEqual(_kill_browser_processes(), (2, 2, []))
        command = run.call_args.args[0]
        script = command[command.index("-Command") + 1]
        self.assertIn("Stop-Process -Id $process.Id -Force", script)
        self.assertNotIn("Stop-Process -Name", script)

    @patch("main.webbrowser.open", return_value=True)
    def test_default_browser_launcher_uses_standard_library(self, open_browser):
        self.assertTrue(_open_default_browser())
        open_browser.assert_called_once_with("about:blank", new=2, autoraise=True)


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil

import browsers
from config import DEFAULT_MAPPINGS, Settings, load_settings, save_settings


def fake_process(pid):
    process = MagicMock()
    process.pid = pid
    return process


class BrowserTests(unittest.TestCase):
    @patch("browsers.psutil.process_iter")
    def test_finds_only_browser_processes(self, process_iter):
        process_iter.return_value = [
            SimpleNamespace(pid=1, info={"name": "Chrome.exe"}),
            SimpleNamespace(pid=2, info={"name": "msedgewebview2.exe"}),
            SimpleNamespace(pid=3, info={"name": "python.exe"}),
            SimpleNamespace(pid=4, info={"name": None}),
        ]
        self.assertEqual([p.pid for p in browsers._browser_processes()], [1])

    @patch("browsers._post_close", return_value=True)
    @patch("browsers._top_level_windows", return_value=[101, 102])
    @patch("browsers._browser_processes")
    def test_close_asks_each_browser_window_to_close(self, processes, windows, post_close):
        processes.return_value = [fake_process(10), fake_process(11)]
        self.assertEqual(browsers.close_browsers(), "Asked 2 browser window(s) to close.")
        windows.assert_called_once_with({10, 11})
        self.assertEqual([c.args[0] for c in post_close.call_args_list], [101, 102])
        for process in processes.return_value:
            process.kill.assert_not_called()

    @patch("browsers._browser_processes", return_value=[])
    def test_close_with_no_browsers(self, _processes):
        self.assertEqual(browsers.close_browsers(), "No browsers are running.")

    @patch("browsers._browser_processes")
    def test_kill_counts_exited_and_denied_processes(self, processes):
        ok, gone, denied = fake_process(1), fake_process(2), fake_process(3)
        gone.kill.side_effect = psutil.NoSuchProcess(2)
        denied.kill.side_effect = psutil.AccessDenied(3)
        processes.return_value = [ok, gone, denied]
        message = browsers.kill_browsers()
        self.assertIn("Force-killed 2 of 3", message)
        self.assertIn("3: access denied", message)

    @patch("browsers.webbrowser.open", return_value=True)
    def test_open_blank_tab(self, open_browser):
        self.assertEqual(browsers.open_blank_tab(), "Opened a blank browser tab.")
        open_browser.assert_called_once_with("about:blank", new=2, autoraise=True)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "config.json"

    def tearDown(self):
        self.directory.cleanup()

    def test_missing_file_gives_defaults(self):
        settings, warnings = load_settings(self.path)
        self.assertEqual(settings.mappings, DEFAULT_MAPPINGS)
        self.assertEqual(warnings, [])

    def test_round_trip(self):
        settings = Settings(
            camera_index=2, camera_name="USB CAMERA", recognizer="landmarks",
            avatar_separate=False, virtual_camera="OBS Virtual Camera",
        )
        settings.mappings["thumbs_down"] = "browser:close"
        save_settings(settings, self.path)
        loaded, warnings = load_settings(self.path)
        self.assertEqual(warnings, [])
        self.assertEqual(loaded, settings)

    def test_bad_values_are_ignored_with_warnings(self):
        self.path.write_text(json.dumps({
            "camera_index": -1,
            "recognizer": "magic",
            "min_score": 3,
            "mappings": {
                "fist": "keys:space",
                "wave": "browser:kill",
                "Open palm": "Space",
                "peace": "rm -rf",
            },
            "avatar_separate": "yes",
            "camera_name": 3,
            "virtual_camera": "x" * 500,
        }), encoding="utf-8")
        settings, warnings = load_settings(self.path)
        self.assertEqual(settings.camera_index, 0)
        self.assertEqual(settings.recognizer, "model")
        self.assertEqual(settings.mappings["fist"], "keys:space")
        self.assertEqual(settings.mappings["wave"], DEFAULT_MAPPINGS["wave"])
        self.assertEqual(settings.mappings["peace"], DEFAULT_MAPPINGS["peace"])
        self.assertTrue(settings.avatar_separate)
        self.assertEqual((settings.camera_name, settings.virtual_camera), ("", ""))
        self.assertEqual(len(warnings), 9)

    def test_unreadable_file_gives_defaults(self):
        self.path.write_text("{not json", encoding="utf-8")
        settings, warnings = load_settings(self.path)
        self.assertEqual(settings, Settings())
        self.assertEqual(len(warnings), 1)


if __name__ == "__main__":
    unittest.main()

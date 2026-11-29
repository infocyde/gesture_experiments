import unittest

from fasthtml.common import to_xml

from starlette.testclient import TestClient

from config import DEFAULT_MAPPINGS
from controller import GestureController
from actions import ACTIONS
from avatar_ui import virtual_camera_panel
from webapp import COOKIE, camera_panel, create_app, readout

PORT = 54321
TOKEN = "test-token"
ORIGIN = f"http://127.0.0.1:{PORT}"


class FakeEngine:
    closed = False

    def __init__(self):
        self.controller = GestureController(DEFAULT_MAPPINGS)
        self.calls = []
        self.camera_index = 0
        self.virtual_camera = {
            "state": "off", "device": "OBS Virtual Camera",
            "devices": ("OBS Virtual Camera",), "error": "",
        }

    def snapshot(self):
        return {
            "camera_state": "stopped",
            "camera_index": self.camera_index,
            "camera_name": "FHD Camera",
            "cameras": ((0, "FHD Camera"), (1, "USB CAMERA"), (2, "OBS Virtual Camera")),
            "virtual_camera": dict(self.virtual_camera),
            "recognizer": "model",
            "armed": self.controller.armed,
            "gesture": None,
            "gesture_label": None,
            "hand_count": 0,
            "diagnostic": "",
            "avatar": {
                "status": "no_avatar",
                "version": 0,
                "calibration": 0.0,
                "expression": 1.0,
                "head": 1.0,
                "separate": True,
                "layers": False,
                "tracking_on": False,
                "notice": None,
            },
            "action": None,
            "progress": 0.0,
            "mappings": dict(self.controller.mappings),
            "log": (),
        }

    def set_armed(self, armed):
        self.calls.append(("armed", armed))
        self.controller.armed = armed

    def set_mapping(self, trigger, action_id):
        self.calls.append(("mapping", trigger, action_id))
        from config import mapping_problem

        problem = mapping_problem(trigger, action_id)
        if not problem:
            self.controller.mappings[trigger] = action_id
        return problem

    def start(self, index):
        self.calls.append(("start", index))

    def select_camera(self, index):
        self.calls.append(("select", index))

    def refresh_cameras(self):
        self.calls.append(("refresh",))

    def start_virtual_camera(self, name=""):
        self.calls.append(("vcam start", name))

    def stop_virtual_camera(self):
        self.calls.append(("vcam stop",))

    def select_virtual_camera(self, name):
        self.calls.append(("vcam select", name))

    def add_log(self, message, level="info"):
        self.calls.append(("log", message))

    def avatar_mesh_json(self):
        return {"hasAvatar": False, "version": 0}

    def avatar_layer_path(self, layer):
        from avatar import layer_path
        from pathlib import Path

        return layer_path(Path("no-such-folder"), layer)

    def set_avatar_from_upload(self, data):
        self.calls.append(("upload", len(data)))
        return None

    def recalibrate_face(self):
        self.calls.append(("recalibrate",))

    def set_avatar_settings(self, expression, head, separate):
        self.calls.append(("settings", expression, head, separate))


class WebAppSecurityTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(
            create_app(self.engine, TOKEN, PORT), base_url=ORIGIN, follow_redirects=False
        )

    def launch(self):
        response = self.client.get(f"/launch?token={TOKEN}")
        self.assertEqual(response.status_code, 303)
        self.assertIn("samesite=strict", response.headers["set-cookie"].lower())
        self.assertIn("httponly", response.headers["set-cookie"].lower())

    def test_pages_need_the_launch_cookie(self):
        self.assertEqual(self.client.get("/").status_code, 403)
        self.assertEqual(self.client.get("/video").status_code, 403)
        self.assertEqual(self.client.get("/app.css").status_code, 403)

    def test_wrong_launch_token_is_rejected(self):
        self.assertEqual(self.client.get("/launch?token=nope").status_code, 403)
        self.assertEqual(self.client.get("/launch?token=caf%C3%A9").status_code, 403)

    def test_launch_then_page_loads(self):
        self.launch()
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Turn on actions", response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertRegex(response.text, r'href="/app.css\?v=\d+"')
        self.assertEqual(self.client.get("/app.css").status_code, 200)

    def test_other_hosts_are_rejected(self):
        self.launch()
        response = self.client.get("/", headers={"host": f"evil.example:{PORT}"})
        self.assertEqual(response.status_code, 403)

    def test_posts_need_a_matching_origin(self):
        self.launch()
        for origin in (None, "https://evil.example", "null"):
            headers = {"origin": origin} if origin else {}
            response = self.client.post("/armed", data={"armed": "1"}, headers=headers)
            self.assertEqual(response.status_code, 403, origin)
        self.assertFalse(self.engine.controller.armed)

        response = self.client.post("/armed", data={"armed": "1"}, headers={"origin": ORIGIN})
        self.assertEqual(response.status_code, 204)
        self.assertTrue(self.engine.controller.armed)

    def test_mapping_change_returns_the_updated_row(self):
        self.launch()
        response = self.client.post(
            "/mapping/thumbs_down", data={"action": "browser:close"}, headers={"origin": ORIGIN}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn('id="row-thumbs_down"', response.text)
        self.assertIn("Hold 1.5 s", response.text)

    def test_invalid_mapping_shows_an_error(self):
        self.launch()
        response = self.client.post(
            "/mapping/wave", data={"action": "browser:kill"}, headers={"origin": ORIGIN}
        )
        self.assertIn("be triggered by a wave", response.text)
        self.assertEqual(self.engine.controller.mappings["wave"], "effect:shake")

    def test_camera_number_is_validated(self):
        self.launch()
        for index in ("99", "-1", "1"):
            self.client.post("/camera/start", data={"camera_index": index}, headers={"origin": ORIGIN})
        self.assertEqual([c for c in self.engine.calls if c[0] == "start"], [("start", 1)])
        logged = [c[1] for c in self.engine.calls if c[0] == "log"]
        self.assertEqual(len(logged), 2)
        self.assertIn("isn't connected", logged[0])

    def test_camera_choice_and_refresh(self):
        self.launch()
        self.client.post("/camera/select", data={"camera_index": "1"}, headers={"origin": ORIGIN})
        self.client.post("/camera/select", data={"camera_index": "-1"}, headers={"origin": ORIGIN})
        self.client.post("/cameras/refresh", headers={"origin": ORIGIN})
        self.assertEqual(
            [c for c in self.engine.calls if c[0] in ("select", "refresh")],
            [("select", 1), ("refresh",)],
        )


class CameraPanelTests(unittest.TestCase):
    def snap(self, **changes):
        snap = FakeEngine().snapshot()
        snap.update(changes)
        return snap

    def test_lists_cameras_by_name_with_the_chosen_one_selected(self):
        html = to_xml(camera_panel(self.snap(camera_index=1)))
        self.assertIn('<option value="0">FHD Camera</option>', html)
        self.assertIn('<option value="1" selected>USB CAMERA</option>', html)

    def test_unplugged_camera_is_shown_as_not_connected(self):
        html = to_xml(camera_panel(self.snap(camera_index=-1)))
        self.assertIn('<option value="-1" selected>FHD Camera (not connected)</option>', html)

    def test_falls_back_to_numbers_when_cameras_cant_be_listed(self):
        html = to_xml(camera_panel(self.snap(cameras=(), camera_index=5)))
        self.assertIn('<option value="5" selected>Camera 5</option>', html)
        self.assertIn('<option value="0">Camera 0</option>', html)

    def test_list_is_locked_while_the_camera_runs(self):
        html = to_xml(camera_panel(self.snap(camera_state="running")))
        self.assertIn("Stop camera", html)
        self.assertRegex(html, r"<select[^>]*disabled")


class AvatarRouteTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(
            create_app(self.engine, TOKEN, PORT), base_url=ORIGIN, follow_redirects=False
        )

    def test_avatar_routes_need_the_launch_cookie(self):
        for path in ("/avatar/mesh", "/avatar/image/person", "/avatar/stream"):
            self.assertEqual(self.client.get(path).status_code, 403, path)

    def test_mesh_without_an_avatar(self):
        self.client.get(f"/launch?token={TOKEN}")
        self.assertEqual(self.client.get("/avatar/mesh").json(), {"hasAvatar": False, "version": 0})
        for layer in ("original", "person", "background", "..%2Fconfig.json", "secret"):
            self.assertEqual(self.client.get(f"/avatar/image/{layer}").status_code, 404, layer)

    def test_upload_hands_the_file_to_the_engine_and_returns_to_the_tab(self):
        self.client.get(f"/launch?token={TOKEN}")
        response = self.client.post(
            "/avatar/upload",
            files={"picture": ("face.png", b"12345", "image/png")},
            headers={"origin": ORIGIN},
        )
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/#avatar")
        self.assertIn(("upload", 5), self.engine.calls)

    def test_upload_from_another_site_is_blocked(self):
        self.client.get(f"/launch?token={TOKEN}")
        response = self.client.post(
            "/avatar/upload",
            files={"picture": ("face.png", b"12345", "image/png")},
            headers={"origin": "https://evil.example"},
        )
        self.assertEqual(response.status_code, 403)
        self.assertNotIn(("upload", 5), self.engine.calls)

    def test_settings_and_recalibrate(self):
        self.client.get(f"/launch?token={TOKEN}")
        headers = {"origin": ORIGIN}
        self.client.post("/avatar/settings", data={"expression": "1.5", "head": "0.4"}, headers=headers)
        self.client.post("/avatar/settings", data={"expression": "1", "head": "1", "separate": "1"}, headers=headers)
        self.client.post("/avatar/recalibrate", headers=headers)
        self.assertIn(("settings", 1.5, 0.4, False), self.engine.calls)
        self.assertIn(("settings", 1.0, 1.0, True), self.engine.calls)
        self.assertIn(("recalibrate",), self.engine.calls)

    def test_virtual_camera_routes(self):
        self.client.get(f"/launch?token={TOKEN}")
        headers = {"origin": ORIGIN}
        self.client.post("/virtual-camera/select", data={"device": "OBS Virtual Camera"}, headers=headers)
        self.client.post("/virtual-camera/start", data={"device": "OBS Virtual Camera"}, headers=headers)
        self.client.post("/virtual-camera/stop", headers=headers)
        self.assertEqual(
            [c for c in self.engine.calls if c[0].startswith("vcam")],
            [("vcam select", "OBS Virtual Camera"), ("vcam start", "OBS Virtual Camera"), ("vcam stop",)],
        )
        response = self.client.post("/virtual-camera/start", headers={"origin": "https://evil.example"})
        self.assertEqual(response.status_code, 403)

    def test_page_has_both_tabs(self):
        self.client.get(f"/launch?token={TOKEN}")
        html = self.client.get("/").text
        self.assertIn('id="tab-gestures"', html)
        self.assertIn('id="tab-avatar"', html)
        self.assertIn('id="avatar-canvas"', html)
        self.assertIn('id="virtual-camera"', html)


class VirtualCameraPanelTests(unittest.TestCase):
    def panel(self, camera_state="stopped", avatar="tracking", **output):
        snap = FakeEngine().snapshot()
        snap["camera_state"] = camera_state
        snap["avatar"]["status"] = avatar
        snap["virtual_camera"].update(output)
        return to_xml(virtual_camera_panel(snap))

    def test_off(self):
        html = self.panel()
        self.assertIn("Start sending", html)
        self.assertIn('hx-post="/virtual-camera/start"', html)
        self.assertIn('<option value="OBS Virtual Camera" selected>', html)
        self.assertIn("Not sending.", html)

    def test_sending(self):
        html = self.panel(camera_state="running", state="on")
        self.assertIn("Stop sending", html)
        self.assertIn("Sending the avatar to OBS Virtual Camera (1280×720, 30 fps).", html)
        self.assertRegex(html, r"<select[^>]*disabled")

    def test_sending_says_why_the_avatar_is_still(self):
        self.assertIn("Start the camera", self.panel(state="on"))
        self.assertIn("placeholder", self.panel(state="on", avatar="no_avatar"))

    def test_error_is_shown(self):
        html = self.panel(state="error", error="Couldn't open OBS Virtual Camera (busy).")
        self.assertIn("busy", html)
        self.assertIn("state-error", html)

    def test_no_virtual_camera_installed(self):
        html = self.panel(devices=(), device="")
        self.assertIn("Install OBS Studio", html)
        self.assertNotIn("Start sending", html)


class ReadoutTests(unittest.TestCase):
    def snap(self, **changes):
        snap = FakeEngine().snapshot()
        snap.update(camera_state="running", hand_count=1, **changes)
        return snap

    def test_blocked_action_says_actions_are_off_not_done(self):
        html = to_xml(readout(self.snap(
            gesture="thumbs_up", gesture_label="Thumbs up",
            action=ACTIONS["browser:open"], progress=1.0, armed=False,
        )))
        self.assertIn("Actions are off", html)
        self.assertNotIn("Done", html)

    def test_done_when_allowed(self):
        html = to_xml(readout(self.snap(
            gesture="thumbs_up", gesture_label="Thumbs up",
            action=ACTIONS["browser:open"], progress=1.0, armed=True,
        )))
        self.assertIn("Done: Open a blank browser tab", html)

    def test_shows_what_each_recognizer_sees(self):
        html = to_xml(readout(self.snap(diagnostic="Model sees Open palm (45%). Finger rules see Open palm.")))
        self.assertIn("Model sees Open palm (45%)", html)


if __name__ == "__main__":
    unittest.main()

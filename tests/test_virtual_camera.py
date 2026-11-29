import json
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from avatar_logic import NUM_FACE_POINTS, build_avatar_mesh
from avatar_render import MOUTH_BGR, AvatarRenderer, placeholder
from cameras import (
    CameraDevice,
    OutputDevice,
    camera_labels,
    find_camera,
    is_virtual,
    output_devices,
)
from virtualcam import VirtualCamera, friendly_error

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sample_face.json").read_text())
FACE = np.array(FIXTURE["points"], dtype=np.float64)
WIDTH, HEIGHT = FIXTURE["width"], FIXTURE["height"]

CAMERAS = [
    CameraDevice(0, "FHD Camera"),
    CameraDevice(1, "USB CAMERA"),
    CameraDevice(2, "OBS Virtual Camera"),
    CameraDevice(3, "USB CAMERA"),
    CameraDevice(4, "Unity Video Capture #2"),
]


def striped_picture(width=WIDTH, height=HEIGHT):
    """BGRA picture with a colour that changes along x, so moves are measurable."""
    picture = np.zeros((height, width, 4), dtype=np.uint8)
    picture[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    picture[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    picture[:, :, 2] = 128
    picture[:, :, 3] = 255
    return picture


class CameraListTests(unittest.TestCase):
    def test_identical_models_are_numbered(self):
        self.assertEqual(
            camera_labels(CAMERAS),
            [(0, "FHD Camera"), (1, "USB CAMERA"), (2, "OBS Virtual Camera"),
             (3, "USB CAMERA (2)"), (4, "Unity Video Capture #2")],
        )

    def test_saved_camera_is_found_by_name_after_renumbering(self):
        self.assertEqual(find_camera(CAMERAS, 0, "OBS Virtual Camera"), 2)
        self.assertEqual(find_camera(CAMERAS, 3, "USB CAMERA"), 3)  # number picks between twins
        self.assertEqual(find_camera(CAMERAS, 0, "USB CAMERA"), 1)

    def test_unplugged_camera_is_not_found(self):
        self.assertIsNone(find_camera(CAMERAS, 1, "Old Webcam"))

    def test_without_a_name_or_a_list_the_number_is_used(self):
        self.assertEqual(find_camera(CAMERAS, 7, ""), 7)
        self.assertEqual(find_camera([], 1, "USB CAMERA"), 1)

    def test_virtual_cameras_become_outputs_obs_first(self):
        outputs = output_devices(list(reversed(CAMERAS)))
        self.assertEqual(outputs, [
            OutputDevice("OBS Virtual Camera", "obs", None),
            OutputDevice("Unity Video Capture #2", "unitycapture", "Unity Video Capture #2"),
        ])
        self.assertTrue(is_virtual("OBS Virtual Camera"))
        self.assertFalse(is_virtual("USB CAMERA"))

    def test_obs_error_says_what_to_do(self):
        message = friendly_error(OutputDevice("OBS Virtual Camera", "obs", None), RuntimeError("busy"))
        self.assertIn("busy", message)
        self.assertIn("Stop Virtual Camera in OBS", message)


class RendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = build_avatar_mesh(FACE, WIDTH, HEIGHT)
        cls.picture = striped_picture()

    def renderer(self, **kwargs):
        size = kwargs.pop("size", (WIDTH, HEIGHT))
        return AvatarRenderer(self.mesh, self.picture, size=size, **kwargs)

    def test_at_rest_it_shows_the_picture(self):
        renderer = self.renderer()
        frame = renderer.render(self.mesh.points[:, :2])
        self.assertEqual(frame.shape, (HEIGHT, WIDTH, 3))
        difference = np.abs(frame.astype(int) - self.picture[:, :, :3].astype(int))
        if not self.mesh.mouth_open:  # the dark mouth is drawn over the closed lips
            difference[frame == MOUTH_BGR] = 0
        self.assertLess(np.median(difference), 1)
        self.assertLess(np.percentile(difference, 99), 6)

    def test_moving_the_face_moves_the_picture(self):
        renderer = self.renderer()
        moved = self.mesh.points[:, :2].copy()
        moved[:NUM_FACE_POINTS, 0] += 30
        rest = renderer.render(self.mesh.points[:, :2]).astype(int)
        frame = renderer.render(moved).astype(int)
        nose = FACE[1, :2].round().astype(int)  # MediaPipe point 1: nose tip
        x, y = nose
        # Blue grows with x, so content shifted right shows a smaller value there.
        self.assertLess(frame[y, x, 0], rest[y, x, 0] - 6)  # 30 px is about 10 steps of blue
        # The picture's border is pinned: corners don't move.
        self.assertTrue(np.array_equal(frame[2, 2], rest[2, 2]))

    def test_fits_the_picture_in_a_wider_frame(self):
        renderer = self.renderer(size=(WIDTH * 2, HEIGHT))
        frame = renderer.render(self.mesh.points[:, :2])
        self.assertEqual(frame.shape, (HEIGHT, WIDTH * 2, 3))
        self.assertEqual(renderer.offset, (WIDTH // 2, 0))

    def test_missing_or_stale_positions_show_the_avatar_at_rest(self):
        renderer = self.renderer()
        rest = renderer.render(self.mesh.points[:, :2])
        self.assertTrue(np.array_equal(renderer.render(None), rest))
        self.assertTrue(np.array_equal(renderer.render(np.zeros((5, 2))), rest))

    def test_layers_follow_the_separate_setting(self):
        person = self.picture.copy()
        person[:, :, 3] = 0  # an invisible person: only the background plate shows
        background = np.zeros_like(self.picture)
        background[:, :, 2] = 255
        background[:, :, 3] = 255
        renderer = self.renderer(person=person, background=background)
        layered = renderer.render(self.mesh.points[:, :2], separate=True)
        whole = renderer.render(self.mesh.points[:, :2], separate=False)
        self.assertEqual(tuple(layered[5, 5]), (0, 0, 255))
        self.assertEqual(tuple(whole[5, 5]), tuple(self.picture[5, 5, :3]))

    def test_placeholder(self):
        frame = placeholder("Hello", (320, 180))
        self.assertEqual(frame.shape, (180, 320, 3))
        self.assertGreater(len(np.unique(frame.reshape(-1, 3), axis=0)), 1)  # some text drawn


class FakeOutput:
    """Stands in for pyvirtualcam.Camera; stops the sender after some frames."""

    def __init__(self, stop: threading.Event, frames: int, after_send=None):
        self.sent = []
        self.stop, self.frames, self.after_send = stop, frames, after_send

    def send(self, frame):
        self.sent.append(frame)
        if self.after_send:
            self.after_send(len(self.sent))
        if len(self.sent) >= self.frames:
            self.stop.set()

    def sleep_until_next_frame(self):
        pass


class SenderTests(unittest.TestCase):
    def test_sends_a_placeholder_without_an_avatar(self):
        camera = VirtualCamera(lambda: (0, 0, None, None, True), Path("."), print, lambda d: None,
                               size=(64, 36))
        output = FakeOutput(camera._stop, 3)
        camera._send_frames(output)
        self.assertEqual(len(output.sent), 3)
        self.assertEqual(output.sent[0].shape, (36, 64, 3))

    def test_redraws_only_when_the_face_moves(self):
        mesh = build_avatar_mesh(FACE, WIDTH, HEIGHT)
        state = {"seq": 1}
        camera = VirtualCamera(
            lambda: (state["seq"], 7, mesh, mesh.points[:, :2], True),
            Path("."), print, lambda d: None, size=(64, 36),
        )
        renders = []

        class CountingRenderer:
            def render(self, positions, separate):
                renders.append(1)
                return np.zeros((36, 64, 3), np.uint8)

        import virtualcam

        original = virtualcam.load_renderer
        virtualcam.load_renderer = lambda folder, mesh, size: CountingRenderer()
        try:
            # The face moves once, after the second frame.
            output = FakeOutput(camera._stop, 5, lambda sent: state.update(seq=2) if sent == 2 else None)
            camera._send_frames(output)
            self.assertEqual((len(output.sent), len(renders)), (5, 2))
        finally:
            virtualcam.load_renderer = original

    def test_subscribes_to_face_tracking_while_sending_and_reports_errors(self):
        counts = []
        logs = []
        camera = VirtualCamera(
            lambda: (0, 0, None, None, True), Path("."),
            lambda message, level: logs.append(level), counts.append,
        )
        with mock.patch("pyvirtualcam.Camera", side_effect=RuntimeError("in use")):
            camera.start(OutputDevice("Nothing", "obs", None))
            camera._thread.join(5)
        self.assertEqual(counts, [1, -1])
        self.assertEqual(camera.state, "error")
        self.assertIn("Couldn't open Nothing", camera.error)
        self.assertIn("error", logs)


if __name__ == "__main__":
    unittest.main()

import json
import math
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import face_topology as topo
from avatar_logic import (
    CALIBRATION_SECONDS,
    NUM_FACE_POINTS,
    OneEuroFilter,
    Puppet,
    build_avatar_mesh,
    ear_clip,
    fit_similarity,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sample_face.json").read_text())
FACE = np.array(FIXTURE["points"], dtype=np.float64)
WIDTH, HEIGHT = FIXTURE["width"], FIXTURE["height"]
LOWER_INNER_LIP = [95, 88, 178, 87, 14, 317, 402, 318, 324]


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def below_mouth():
    """Lower lip, chin and jaw points: what moves when the mouth opens."""
    lower = {i for i in range(NUM_FACE_POINTS) if FACE[i, 1] > FACE[14, 1] + 0.5}
    return sorted((lower | set(LOWER_INNER_LIP)) - set(topo.INNER_LIPS) | set(LOWER_INNER_LIP))


def edge_uses(triangles):
    uses = Counter()
    for t in triangles:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            uses[(min(a, b), max(a, b))] += 1
    return uses


def loop_edges(loop):
    return [(min(a, b), max(a, b)) for a, b in zip(loop, loop[1:] + loop[:1])]


def calibrated_puppet(user=FACE, avatar=FACE, **options):
    puppet = Puppet(build_avatar_mesh(avatar, WIDTH, HEIGHT), smoothing=False, **options)
    for step in range(int(CALIBRATION_SECONDS / 0.1) + 2):
        puppet.update(user, step * 0.1)
    assert puppet.status() == "tracking"
    return puppet


class TopologyTests(unittest.TestCase):
    def test_face_mesh_is_a_clean_surface_with_eye_and_mouth_holes(self):
        uses = edge_uses(topo.FACE_TRIANGLES)
        self.assertEqual(len(topo.FACE_TRIANGLES), 852)
        self.assertLessEqual(max(uses.values()), 2)
        open_edges = {e for e, n in uses.items() if n == 1}
        expected = set()
        for loop in (topo.FACE_OVAL, topo.LEFT_EYE, topo.RIGHT_EYE, topo.INNER_LIPS):
            expected |= set(loop_edges(loop))
        self.assertEqual(open_edges, expected)


class GeometryTests(unittest.TestCase):
    def test_fit_similarity_recovers_a_known_transform(self):
        rng = np.random.default_rng(1)
        source = rng.normal(size=(30, 3))
        rotation = cv2.Rodrigues(np.array([0.1, -0.3, 0.2]))[0]
        target = 1.7 * source @ rotation.T + np.array([4.0, -2.0, 1.0])
        scale, fitted, translation = fit_similarity(source, target)
        self.assertAlmostEqual(scale, 1.7, places=6)
        np.testing.assert_allclose(fitted, rotation, atol=1e-6)
        np.testing.assert_allclose(translation, [4.0, -2.0, 1.0], atol=1e-6)

    def test_ear_clip_triangulates_a_concave_outline(self):
        points = np.array([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]], dtype=float)
        triangles = ear_clip(points, (0, 1, 2, 3, 4))
        self.assertEqual(len(triangles), 3)
        area = sum(
            abs(cross2(points[b] - points[a], points[c] - points[a])) / 2 for a, b, c in triangles
        )
        self.assertAlmostEqual(area, 16 - 6)  # square minus the notch


class MeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = build_avatar_mesh(FACE, WIDTH, HEIGHT)

    def test_mesh_has_no_cracks(self):
        uses = edge_uses(self.mesh.triangles)
        self.assertLessEqual(max(uses.values()), 2)
        border = self.mesh.border_start
        open_edges = {e for e, n in uses.items() if n == 1}
        picture_edges = {e for e in open_edges if e[0] >= border and e[1] >= border}
        # Closed mouth in this picture: its outline is the only hole.
        self.assertFalse(self.mesh.mouth_open)
        self.assertEqual(open_edges - picture_edges, set(loop_edges(topo.INNER_LIPS)))

    def test_triangles_are_not_degenerate(self):
        p = self.mesh.points[:, :2]
        t = self.mesh.triangles
        areas = np.abs(cross2(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])) / 2
        self.assertGreater(areas.min(), 1e-3)

    def test_texture_coordinates_stay_inside_the_picture(self):
        uv = self.mesh.uv
        self.assertGreaterEqual(uv.min(), 0.0)
        self.assertLessEqual(uv.max(), 1.0)

    def test_open_mouth_picture_keeps_the_inside_of_the_mouth(self):
        face = FACE.copy()
        face[below_mouth(), 1] += 25
        mesh = build_avatar_mesh(face, WIDTH, HEIGHT)
        self.assertTrue(mesh.mouth_open)
        uses = edge_uses(mesh.triangles)
        self.assertTrue(all(uses[e] == 2 for e in loop_edges(topo.INNER_LIPS)))

    def test_json_for_the_browser(self):
        data = self.mesh.to_json(version=7)
        self.assertEqual(data["version"], 7)
        self.assertEqual(len(data["uv"]), 2 * len(self.mesh.points))
        self.assertEqual(len(data["neutral"]), 2 * len(self.mesh.points))
        self.assertLess(max(data["triangles"]), 65536)  # fits the browser's 16-bit indices


class PuppetTests(unittest.TestCase):
    def test_needs_an_unbroken_second_to_calibrate(self):
        puppet = Puppet(build_avatar_mesh(FACE, WIDTH, HEIGHT), smoothing=False)
        puppet.update(FACE, 0.0)
        puppet.update(FACE, 0.5)
        puppet.update(None, 0.6)  # face lost: start over
        puppet.update(FACE, 0.7)
        puppet.update(FACE, 1.5)
        self.assertEqual(puppet.status(), "calibrating")
        puppet.update(FACE, 1.75)
        self.assertEqual(puppet.status(), "tracking")

    def test_neutral_face_gives_the_neutral_avatar(self):
        puppet = calibrated_puppet()
        result = puppet.update(FACE, 5.0)
        np.testing.assert_allclose(result, puppet.mesh.points[:, :2], atol=1e-3)

    def test_head_shift_moves_the_avatar_and_respects_the_strength(self):
        shifted = FACE + np.array([30.0, 0.0, 0.0])
        full = calibrated_puppet().update(shifted, 5.0)
        half = calibrated_puppet(head=0.5).update(shifted, 5.0)
        none = calibrated_puppet(head=0.0).update(shifted, 5.0)
        neutral = build_avatar_mesh(FACE, WIDTH, HEIGHT).points[:, :2]
        np.testing.assert_allclose(full[:NUM_FACE_POINTS] - neutral[:NUM_FACE_POINTS], [[15, 0]] * NUM_FACE_POINTS, atol=1e-3)
        np.testing.assert_allclose(half[:NUM_FACE_POINTS] - neutral[:NUM_FACE_POINTS], [[7.5, 0]] * NUM_FACE_POINTS, atol=1e-3)
        np.testing.assert_allclose(none, neutral, atol=1e-3)

    def test_border_stays_pinned_when_the_head_moves(self):
        puppet = calibrated_puppet()
        result = puppet.update(FACE + np.array([30.0, 10.0, 0.0]), 5.0)
        border = puppet.mesh.border_start
        np.testing.assert_allclose(result[border:], puppet.mesh.points[border:, :2], atol=1e-6)

    def test_head_tilt_rotates_the_avatar(self):
        angle = math.radians(10)
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        center = FACE.mean(axis=0)
        tilted = (FACE - center) @ rotation.T + center
        result = calibrated_puppet().update(tilted, 5.0)
        eyes = result[263] - result[33]
        self.assertAlmostEqual(math.degrees(math.atan2(eyes[1], eyes[0])) - math.degrees(math.atan2(*(FACE[263, :2] - FACE[33, :2])[::-1])), 10, delta=0.5)

    def test_opening_the_mouth_moves_the_lower_lip_but_not_the_forehead(self):
        opened = FACE.copy()
        opened[below_mouth(), 1] += 20
        puppet = calibrated_puppet()
        result = puppet.update(opened, 5.0)
        neutral = puppet.mesh.points[:, :2]
        self.assertGreater(result[14, 1] - neutral[14, 1], 15)
        self.assertLess(abs(result[10, 1] - neutral[10, 1]), 3)

    def test_expression_strength_scales_the_movement(self):
        opened = FACE.copy()
        opened[[14, 17, 152], 1] += 20
        neutral_lip = build_avatar_mesh(FACE, WIDTH, HEIGHT).points[14, 1]
        normal = calibrated_puppet().update(opened, 5.0)[14, 1] - neutral_lip
        double = calibrated_puppet(expression=2.0).update(opened, 5.0)[14, 1] - neutral_lip
        self.assertGreater(double, 1.8 * normal)  # a little less than 2x: the dead zone

    def test_movement_transfers_to_a_differently_sized_avatar(self):
        # Avatar picture with the face at half size, elsewhere in the frame.
        small = FACE * np.array([0.5, 0.5, 0.5]) + np.array([100.0, 150.0, 0.0])
        puppet = calibrated_puppet(avatar=small)
        result = puppet.update(FACE + np.array([40.0, 0.0, 0.0]), 5.0)
        shift = result[:NUM_FACE_POINTS] - puppet.mesh.points[:NUM_FACE_POINTS, :2]
        np.testing.assert_allclose(shift, [[10, 0]] * NUM_FACE_POINTS, atol=1e-3)  # half of your shift is copied

    def test_without_a_face_the_avatar_rests(self):
        puppet = calibrated_puppet()
        result = puppet.update(None, 5.0)
        self.assertEqual(puppet.status(), "no_face")
        np.testing.assert_allclose(result, puppet.mesh.points[:, :2])

    def test_without_an_avatar_there_is_nothing_to_draw(self):
        puppet = Puppet(None, smoothing=False)
        self.assertEqual(puppet.status(), "no_avatar")
        self.assertIsNone(puppet.update(FACE, 0.0))


class FilterTests(unittest.TestCase):
    def test_still_input_stays_put_and_jitter_is_reduced(self):
        smoother = OneEuroFilter()
        rng = np.random.default_rng(0)
        outputs = [smoother(np.array([100.0]) + rng.normal(0, 1.0, 1), step / 30) for step in range(90)]
        later = np.array(outputs[30:]).ravel()
        self.assertLess(later.std(), 0.6)
        self.assertAlmostEqual(later.mean(), 100.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()

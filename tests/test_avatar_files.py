import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from avatar import (
    AvatarError,
    update_avatar,
    fill_holes,
    layer_path,
    load_avatar,
    prepare_image,
    save_avatar,
    split_layers,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sample_face.json").read_text())


def encoded(image, extension=".png"):
    ok, data = cv2.imencode(extension, image)
    assert ok
    return data.tobytes()


class PrepareImageTests(unittest.TestCase):
    def test_rejects_files_that_are_not_pictures(self):
        with self.assertRaises(AvatarError):
            prepare_image(b"definitely not a picture")
        with self.assertRaises(AvatarError):
            prepare_image(b"")

    def test_rejects_tiny_pictures(self):
        with self.assertRaises(AvatarError):
            prepare_image(encoded(np.zeros((20, 20, 3), np.uint8)))

    def test_converts_to_bgra_and_shrinks_large_pictures(self):
        image = prepare_image(encoded(np.full((2000, 1500, 3), 128, np.uint8), ".jpg"))
        self.assertEqual(image.shape, (1024, 768, 4))
        self.assertEqual(int(image[0, 0, 3]), 255)

    def test_grayscale_and_transparency_are_kept(self):
        gray = prepare_image(encoded(np.full((100, 100), 50, np.uint8)))
        self.assertEqual(gray.shape, (100, 100, 4))
        clear = np.zeros((100, 100, 4), np.uint8)
        self.assertEqual(int(prepare_image(encoded(clear))[0, 0, 3]), 0)


def scene(width=200, height=160, transparent=False):
    """A blue wall with a red 'person' rectangle in the middle, and its mask."""
    image = np.zeros((height, width, 4), np.uint8)
    image[:, :] = (200, 120, 40, 0 if transparent else 255)  # BGRA blue wall
    mask = np.zeros((height, width), np.float32)
    mask[40:120, 70:130] = 1.0
    image[40:120, 70:130] = (30, 30, 220, 255)  # red person
    return image, mask


class BackgroundSeparationTests(unittest.TestCase):
    def test_fill_holes_continues_the_surrounding_colour(self):
        values = np.zeros((64, 64, 3), np.float32)
        values[:, :] = (10, 100, 200)
        weight = np.ones((64, 64), np.float32)
        weight[20:44, 20:44] = 0
        values[20:44, 20:44] = 255  # junk in the hole must not leak out
        filled = fill_holes(values, weight)
        np.testing.assert_allclose(filled[32, 32], (10, 100, 200), atol=0.5)
        np.testing.assert_allclose(filled[0, 0], (10, 100, 200), atol=1e-3)

    def test_fill_holes_blends_between_different_sides(self):
        values = np.zeros((64, 64), np.float32)
        values[:, :32] = 0
        values[:, 32:] = 200
        weight = np.ones((64, 64), np.float32)
        weight[:, 24:40] = 0
        filled = fill_holes(values, weight)[:, :, 0]
        self.assertLess(filled[32, 26], filled[32, 37])  # a gradient across the gap
        self.assertTrue(0 < filled[32, 32] < 200)

    def test_nothing_known_gives_nothing(self):
        self.assertEqual(fill_holes(np.ones((8, 8, 3)), np.zeros((8, 8))).max(), 0)

    def test_person_layer_is_transparent_outside_the_person(self):
        image, mask = scene()
        person, _ = split_layers(image, mask)
        self.assertEqual(int(person[5, 5, 3]), 0)
        self.assertEqual(int(person[80, 100, 3]), 255)
        np.testing.assert_array_equal(person[80, 100, :3], image[80, 100, :3])

    def test_background_plate_fills_in_where_the_person_was(self):
        image, mask = scene()
        _, background = split_layers(image, mask)
        np.testing.assert_allclose(background[80, 100, :3], (200, 120, 40), atol=2)
        self.assertEqual(int(background[80, 100, 3]), 255)

    def test_background_plate_keeps_the_real_picture_next_to_the_person(self):
        image = np.zeros((640, 800, 4), np.uint8)
        image[:, :] = (200, 120, 40, 255)
        image[:, ::7] = (90, 90, 90, 255)  # some texture, so a blur would show
        mask = np.zeros((640, 800), np.float32)
        mask[200:450, 300:500] = 1.0
        image[200:450, 300:500] = (30, 30, 220, 255)
        _, background = split_layers(image, mask)
        # 10-15 px left of the person: inside the margin the guess ignores, but
        # not under the person, so the plate must show the original wall.
        np.testing.assert_allclose(background[300, 285:291], image[300, 285:291], atol=2)
        np.testing.assert_array_equal(background[5, 5], image[5, 5])
        # Under the person it's the guessed wall, not the person's red.
        self.assertLess(int(background[300, 400, 2]), 120)

    def test_the_layers_stacked_look_like_the_original(self):
        # Textured wall, and a person mask with a soft 12-pixel edge like the
        # segmenter's. Person over background, at rest, must match the upload.
        image = np.zeros((300, 400, 4), np.uint8)
        image[:, :] = (200, 120, 40, 255)
        image[:, ::5] = (60, 200, 60, 255)
        image[80:220, 150:250] = (30, 30, 220, 255)
        mask = np.zeros((300, 400), np.float32)
        mask[80:220, 150:250] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), 4)
        person, background = split_layers(image, mask)
        a = person[:, :, 3:4].astype(np.float32) / 255
        stacked = person[:, :, :3] * a + background[:, :, :3] * (1 - a)
        error = np.abs(stacked - image[:, :, :3]).max(axis=2)
        self.assertLess(float(error.mean()), 1.0)
        self.assertLess(float(np.mean(error > 30)), 0.01)  # only a hairline at the edge

    def test_transparent_backgrounds_stay_transparent(self):
        image, mask = scene(transparent=True)
        _, background = split_layers(image, mask)
        self.assertEqual(int(background[:, :, 3].max()), 0)


class SaveLoadTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.assertIsNone(load_avatar(folder))
            image = np.zeros((FIXTURE["height"], FIXTURE["width"], 4), np.uint8)
            version = save_avatar(folder, image, np.array(FIXTURE["points"]))
            saved = load_avatar(folder)
            self.assertEqual(saved.version, version)
            self.assertFalse(saved.has_layers)
            self.assertEqual((saved.mesh.width, saved.mesh.height), (FIXTURE["width"], FIXTURE["height"]))

    def test_layers_are_saved_added_and_cleared(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            image = np.zeros((FIXTURE["height"], FIXTURE["width"], 4), np.uint8)
            points = np.array(FIXTURE["points"])
            save_avatar(folder, image, points, layers=(image, image))
            self.assertTrue(load_avatar(folder).has_layers)

            # A new picture without layers mustn't keep the old picture's layers.
            first = save_avatar(folder, image, points)
            self.assertFalse(load_avatar(folder).has_layers)
            self.assertFalse(layer_path(folder, "person").exists())

            later = update_avatar(folder, (image, image), None)
            saved = load_avatar(folder)
            self.assertTrue(saved.has_layers)
            self.assertGreaterEqual(later, first)
            self.assertEqual(saved.version, later)

    def test_layer_names_come_from_a_fixed_list(self):
        folder = Path("avatars")
        self.assertEqual(layer_path(folder, "person"), folder / "person.png")
        self.assertIsNone(layer_path(folder, "../config.json"))
        self.assertIsNone(layer_path(folder, "avatar.json"))

    def test_broken_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "avatar.json").write_text("{broken")
            self.assertIsNone(load_avatar(folder))


if __name__ == "__main__":
    unittest.main()

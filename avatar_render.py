"""Draws the avatar in Python, for the virtual camera.

The window draws the avatar with WebGL (static/avatar.js). The virtual camera
must keep running while that window is minimized or hidden behind a video
call, so it draws the same mesh here with NumPy and OpenCV instead:

1. Each mesh triangle gets the affine map from where it is now (output
   pixels) back to where it is in the picture (texture pixels).
2. The triangles are rasterized into an image of triangle numbers, so every
   output pixel knows its triangle, hence its map. That gives a per-pixel
   lookup table for cv2.remap: a piecewise-affine warp in one call.
3. The warped person (or whole picture) is blended over a fixed background:
   a blurred, cover-fitted backdrop plus, with layers, the still background
   plate. Same order as the WebGL view.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import face_topology as topo
from avatar import LAYER_FILES
from avatar_logic import AvatarMesh


OUTPUT_SIZE = (1280, 720)  # what video calls expect
MOUTH_BGR = (20, 13, 43)  # inside of the mouth; avatar.js MOUTH_COLOR
BACKDROP_BLUR = 24  # px at 720 lines; app.css .avatar-stage::before
BACKGROUND_BGR = (43, 33, 23)  # --ink, behind fully transparent pictures
_SHIFT = 4  # fillPoly fixed-point bits: corners land on 1/16 pixel
_OFF_PICTURE = -1e6  # remap coordinate for pixels no triangle covers


def _premultiply(bgra: np.ndarray) -> np.ndarray:
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255
    out = bgra.astype(np.float32)
    out[:, :, :3] *= alpha
    return np.round(out).astype(np.uint8)


def _over(base: np.ndarray, premultiplied: np.ndarray) -> np.ndarray:
    """``premultiplied`` (BGRA) over ``base`` (BGR), both uint8 and the same size."""
    # OpenCV's 8-bit maths: several times faster than floats at 1280×720.
    see_through = cv2.subtract(255, cv2.extractChannel(premultiplied, 3))
    kept = cv2.multiply(base, cv2.merge([see_through] * 3), scale=1 / 255)
    return cv2.add(kept, cv2.cvtColor(premultiplied, cv2.COLOR_BGRA2BGR))


def _as_bgra(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def _backdrop(bgra: np.ndarray, width: int, height: int) -> np.ndarray:
    """The picture scaled to cover the frame, blurred: fills space beside it."""
    h, w = bgra.shape[:2]
    scale = max(width / w, height / h)
    cover = cv2.resize(
        bgra, (max(width, round(w * scale)), max(height, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    y0 = (cover.shape[0] - height) // 2
    x0 = (cover.shape[1] - width) // 2
    cover = cover[y0:y0 + height, x0:x0 + width]
    base = np.full((height, width, 3), BACKGROUND_BGR, dtype=np.uint8)
    flat = _over(base, _premultiply(cover))
    # Blur small, then scale up: same look as a big blur, a fraction of the work.
    small = cv2.resize(flat, (max(1, width // 8), max(1, height // 8)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), BACKDROP_BLUR * height / 720 / 8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


class AvatarRenderer:
    """Draws one avatar picture's mesh into fixed-size BGR frames."""

    def __init__(
        self,
        mesh: AvatarMesh,
        original: np.ndarray,
        person: np.ndarray | None = None,
        background: np.ndarray | None = None,
        size: tuple[int, int] = OUTPUT_SIZE,
    ) -> None:
        width, height = size
        self.mesh = mesh
        self.size = size
        # Fit the picture in the frame, centred; the backdrop fills the rest.
        scale = min(width / mesh.width, height / mesh.height)
        self.fit = (max(1, round(mesh.width * scale)), max(1, round(mesh.height * scale)))
        self.offset = ((width - self.fit[0]) // 2, (height - self.fit[1]) // 2)
        self.picture_scale = np.array(
            [self.fit[0] / mesh.width, self.fit[1] / mesh.height], dtype=np.float64
        )

        def fitted(image: np.ndarray) -> np.ndarray:
            return _premultiply(cv2.resize(_as_bgra(image), self.fit, interpolation=cv2.INTER_AREA))

        self.layered = person is not None and background is not None
        self.textures = {"original": fitted(original)}
        plate_source = original
        if self.layered:
            self.textures["person"] = fitted(person)
            plate_source = background
        backdrop = _backdrop(_as_bgra(plate_source), width, height)
        self.bases = {"whole": backdrop}
        if self.layered:
            layered = backdrop.copy()
            x, y = self.offset
            region = layered[y:y + self.fit[1], x:x + self.fit[0]]
            region[:] = _over(region, fitted(background))
            self.bases["layered"] = layered

        # Where each vertex is in the fitted textures.
        self.source = mesh.points[:, :2] * self.picture_scale
        triangles = np.asarray(mesh.triangles, dtype=np.int64)
        lips = list(topo.INNER_LIPS)
        if not mesh.mouth_open:
            # The mesh has a hole at the mouth, filled dark below. Warping across
            # it too keeps the lookup table smooth at the lips' edge.
            hole = np.array(
                [(lips[0], lips[i], lips[i + 1]) for i in range(1, len(lips) - 1)], dtype=np.int64
            )
            triangles = np.vstack([hole, triangles])  # drawn first: real triangles win
        self.triangles = triangles
        self.lips = np.array(lips)
        # The lookup table is worked out at half resolution, then scaled up:
        # it's piecewise linear and continuous, so scaling loses next to
        # nothing, and it's four times less work (the slow part).
        fw, fh = self.fit
        self._map_size = ((fw + 1) // 2, (fh + 1) // 2)
        mw, mh = self._map_size
        self._map_scale = np.array([mw / fw, mh / fh], dtype=np.float64)
        # Centres of the half-size table's cells, in full-size pixels (how
        # cv2.resize lines the two sizes up).
        xs = (np.arange(mw, dtype=np.float32) + 0.5) * (fw / mw)
        ys = (np.arange(mh, dtype=np.float32) + 0.5) * (fh / mh)
        self._grid = np.meshgrid(xs, ys)

    def render(self, positions: np.ndarray | None, separate: bool = True) -> np.ndarray:
        """One frame (height×width×3 BGR uint8) with the mesh's vertices at
        ``positions`` (M×2, picture pixels, as Puppet.update returns)."""
        layered = self.layered and separate
        frame = self.bases["layered" if layered else "whole"].copy()
        points = None if positions is None else np.asarray(positions, dtype=np.float64)
        if points is None or points.ndim != 2 or len(points) != len(self.mesh.points):
            points = self.mesh.points  # none yet, or still the previous picture's: show it at rest
        target = points[:, :2] * self.picture_scale
        warped = self._warp(self.textures["person" if layered else "original"], target)
        x, y = self.offset
        region = frame[y:y + self.fit[1], x:x + self.fit[0]]
        region[:] = _over(region, warped)
        if not self.mesh.mouth_open:
            lips = np.round((target[self.lips] - 0.5) * (1 << _SHIFT)).astype(np.int32)
            cv2.fillPoly(region, [lips], MOUTH_BGR, cv2.LINE_AA, _SHIFT)
        return frame

    def _warp(self, texture: np.ndarray, target: np.ndarray) -> np.ndarray:
        corners = target[self.triangles]  # (T, 3, 2) where each triangle is now
        ones = np.ones((*corners.shape[:2], 1))
        dest = np.concatenate([corners, ones], axis=2)  # rows [x, y, 1]
        usable = np.abs(np.linalg.det(dest)) > 1e-6  # skip squashed-flat triangles
        # Per triangle, A (3×2) with [x, y, 1] @ A = where (x, y) is in the texture.
        maps = np.linalg.solve(dest[usable], self.source[self.triangles[usable]])

        # Which triangle covers each cell of the half-size table. 0 = none.
        mw, mh = self._map_size
        owner = np.zeros((mh, mw), dtype=np.int32)
        # OpenCV puts pixel centres on whole numbers; the mesh puts pixel edges there.
        cells = corners[usable] * self._map_scale - 0.5
        fixed = np.round(cells * (1 << _SHIFT)).astype(np.int32)
        for number, triangle in enumerate(fixed, start=1):
            cv2.fillPoly(owner, [triangle], number, cv2.LINE_8, _SHIFT)

        # Coefficients per triangle, with a first row that sends uncovered
        # pixels far off the texture (where remap gives transparent black).
        table = np.zeros((len(maps) + 1, 6), dtype=np.float32)
        table[0, 4:] = _OFF_PICTURE
        table[1:] = maps.reshape(len(maps), 6)
        xs, ys = self._grid
        a = table[owner]
        map_x = a[..., 0] * xs + a[..., 2] * ys + a[..., 4] - 0.5
        map_y = a[..., 1] * xs + a[..., 3] * ys + a[..., 5] - 0.5
        if self._map_size != self.fit:
            map_x = cv2.resize(map_x, self.fit, interpolation=cv2.INTER_LINEAR)
            map_y = cv2.resize(map_y, self.fit, interpolation=cv2.INTER_LINEAR)
        return cv2.remap(
            texture, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )


def load_renderer(folder: Path, mesh: AvatarMesh, size: tuple[int, int] = OUTPUT_SIZE) -> AvatarRenderer:
    """A renderer for the avatar saved in ``folder`` (see avatar.save_avatar)."""

    def read(layer: str) -> np.ndarray | None:
        path = folder / LAYER_FILES[layer]
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None

    original = read("original")
    if original is None:
        raise OSError("The saved avatar picture couldn't be read.")
    person, background = read("person"), read("background")
    if person is None or background is None:
        person = background = None
    return AvatarRenderer(mesh, original, person, background, size)


def placeholder(message: str, size: tuple[int, int] = OUTPUT_SIZE) -> np.ndarray:
    """A plain frame with a short message, for when there's no avatar to show."""
    width, height = size
    frame = np.full((height, width, 3), BACKGROUND_BGR, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = height / 720 * 1.1
    (text_width, text_height), _ = cv2.getTextSize(message, font, scale, 2)
    cv2.putText(
        frame, message, ((width - text_width) // 2, (height + text_height) // 2),
        font, scale, (200, 196, 190), 2, cv2.LINE_AA,
    )
    return frame

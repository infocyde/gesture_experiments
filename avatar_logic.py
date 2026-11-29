"""Face-to-avatar motion transfer. Pure math: no camera, model or UI code.

How it works:
1. The avatar picture gets the same 478 face points as the user (detected once
   at upload), plus extra points around the head and on the picture's border.
   Those points are joined into triangles (the mesh).
2. The user's relaxed face is captured as their "neutral" pose.
3. Every frame, the user's points are lined up against their neutral points.
   The best-fit rotation/scale/shift is the head pose; what's left over is the
   expression (mouth open, brows raised...).
4. The expression is rescaled to the avatar's proportions and added to the
   avatar's neutral points, then the head pose is applied. The browser warps
   each triangle of the picture to the new point positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

import face_topology as topo


NUM_FACE_POINTS = 478
# Points that barely move with expressions; used to measure head pose.
STABLE_POINTS = (
    10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1,
    33, 133, 362, 263,
    127, 356, 234, 454, 21, 251, 54, 284, 103, 332, 67, 297, 109, 338,
)
RING_SCALES = (1.3, 1.75)  # extra rings around the face, for hair and ears
BORDER_STEPS = 6  # pinned points per picture edge
MOUTH_OPEN_RATIO = 0.03  # inner-lip area / mouth width^2 above this = open mouth
CALIBRATION_SECONDS = 1.0
REGION_SCALE_LIMITS = (0.5, 3.0)
# Expression changes smaller than this share of the face width are ignored, so
# the face holds still instead of constantly "swimming" with tracking noise.
DEAD_ZONE_SHARE = 0.012
# How much of your sideways/forward movement in the camera picture the avatar
# copies. Turning and tilting are copied fully (times the head slider); moving
# around in the frame much less, so less of the filled-in background shows.
HEAD_SHIFT_SHARE = 0.5
HEAD_SCALE_SHARE = 0.5
SHOULDER_SHIFT_SHARE = 0.5
SHOULDER_CLEARANCE = 30  # pixels; head-ring points this close to a shoulder are dropped


# ----- geometry helpers --------------------------------------------------------


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares scale, rotation and translation with target ≈ s·R·source + t.

    Umeyama's method; works for 2D or 3D points (rows are points).
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mean_s, mean_t = source.mean(axis=0), target.mean(axis=0)
    xs, xt = source - mean_s, target - mean_t
    covariance = xt.T @ xs / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    d = np.ones(len(singular))
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0  # avoid a reflection
    rotation = u @ np.diag(d) @ vt
    variance = (xs**2).sum() / len(source)
    scale = float((singular * d).sum() / variance) if variance > 0 else 1.0
    translation = mean_t - scale * rotation @ mean_s
    return scale, rotation, translation


def polygon_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _inside(polygon: np.ndarray, point: np.ndarray) -> bool:
    contour = polygon.astype(np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) > 0


def delaunay(points: np.ndarray, indices: list[int]) -> list[tuple[int, int, int]]:
    """Delaunay triangles over points[indices], returned as global indices."""
    xy = points[indices, :2]
    low = xy.min(axis=0) - 2
    high = xy.max(axis=0) + 2
    subdiv = cv2.Subdiv2D((int(low[0]), int(low[1]), int(high[0] - low[0]) + 2, int(high[1] - low[1]) + 2))
    vertex_to_index: dict[int, int] = {}
    for index, (x, y) in zip(indices, xy):
        vertex = subdiv.insert((float(x), float(y)))
        vertex_to_index.setdefault(vertex, index)
    coordinate_to_index = {}
    for vertex, index in vertex_to_index.items():
        point = subdiv.getVertex(vertex)[0]
        coordinate_to_index[(float(point[0]), float(point[1]))] = index
    triangles = []
    for x1, y1, x2, y2, x3, y3 in subdiv.getTriangleList():
        corners = [coordinate_to_index.get((float(x), float(y))) for x, y in ((x1, y1), (x2, y2), (x3, y3))]
        if None not in corners and len(set(corners)) == 3:
            triangles.append(tuple(corners))
    return triangles


def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def ear_clip(points: np.ndarray, loop: tuple[int, ...]) -> list[tuple[int, int, int]]:
    """Triangulate a simple polygon exactly along its outline (no cracks)."""
    remaining = list(loop)
    xy = points[:, :2]
    signed = sum(_cross(np.zeros(2), xy[a], xy[b]) for a, b in zip(remaining, remaining[1:] + remaining[:1]))
    orientation = 1.0 if signed > 0 else -1.0
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    while len(remaining) > 3 and guard < 10 * len(loop):
        guard += 1
        for i in range(len(remaining)):
            a, b, c = remaining[i - 1], remaining[i], remaining[(i + 1) % len(remaining)]
            if _cross(xy[a], xy[b], xy[c]) * orientation <= 0:
                continue  # reflex corner, not an ear
            triangle = np.array([xy[a], xy[b], xy[c]])
            if any(
                _inside(triangle, xy[p]) for p in remaining if p not in (a, b, c)
            ):
                continue
            triangles.append((a, b, c))
            remaining.pop(i)
            break
        else:
            break  # degenerate outline; fan the rest below
    for i in range(1, len(remaining) - 1):
        triangles.append((remaining[0], remaining[i], remaining[i + 1]))
    return triangles


def _fill_eye(points: np.ndarray, loop: tuple[int, ...], iris_center: int) -> list[tuple[int, int, int]]:
    """Fan the eye from the iris centre, so moving the iris moves the eye's texture."""
    if _inside(points[list(loop), :2], points[iris_center, :2]):
        return [(iris_center, a, b) for a, b in zip(loop, loop[1:] + loop[:1])]
    return ear_clip(points, loop)  # iris centre outside the eye outline (eye nearly shut)


# ----- the avatar mesh -----------------------------------------------------------


@dataclass(frozen=True)
class AvatarMesh:
    width: int
    height: int
    points: np.ndarray  # (M, 3) neutral vertices in picture pixels; first 478 are face points
    triangles: np.ndarray  # (T, 3) vertex indices
    ring: np.ndarray  # vertices around the head: follow head pose, not expression
    shoulders: np.ndarray  # 0 or 2 vertices (left, right on screen) that follow your shoulders
    border_start: int  # vertices from here on are pinned to the picture border
    mouth_open: bool  # the picture's mouth is open, so its inside is part of the mesh

    @property
    def uv(self) -> np.ndarray:
        return self.points[:, :2] / np.array([self.width, self.height], dtype=np.float64)

    def to_json(self, version: int) -> dict:
        return {
            "hasAvatar": True,
            "version": version,
            "width": self.width,
            "height": self.height,
            "uv": np.round(self.uv, 5).ravel().tolist(),
            "neutral": np.round(self.points[:, :2], 2).ravel().tolist(),
            "triangles": self.triangles.ravel().tolist(),
            "mouth": list(topo.INNER_LIPS),
            "mouthOpen": self.mouth_open,
        }


def build_avatar_mesh(
    face_points: np.ndarray,
    width: int,
    height: int,
    shoulders: np.ndarray | None = None,
) -> AvatarMesh:
    """Build the warp mesh for an avatar picture from its 478 face points (pixels)."""
    face = np.array(face_points, dtype=np.float64)[:NUM_FACE_POINTS].copy()
    face[:, 0] = face[:, 0].clip(0, width)
    face[:, 1] = face[:, 1].clip(0, height)

    triangles = [tuple(t) for t in topo.FACE_TRIANGLES]
    triangles += _fill_eye(face, topo.LEFT_EYE, topo.LEFT_IRIS[0])
    triangles += _fill_eye(face, topo.RIGHT_EYE, topo.RIGHT_IRIS[0])
    mouth_width = float(np.linalg.norm(face[topo.MOUTH_CORNERS[0], :2] - face[topo.MOUTH_CORNERS[1], :2]))
    mouth_open = polygon_area(face[list(topo.INNER_LIPS), :2]) > MOUTH_OPEN_RATIO * mouth_width**2
    if mouth_open:
        # The picture shows the inside of the mouth (teeth...), so keep it in the mesh.
        triangles += ear_clip(face, topo.INNER_LIPS)

    # Rings around the head carry hair and ears along with head movement.
    oval = face[list(topo.FACE_OVAL)]
    center = oval[:, :2].mean(axis=0)
    ring_z = float(oval[:, 2].mean())
    extra: list[tuple[float, float, float]] = []
    for scale in RING_SCALES:
        for x, y in center + scale * (oval[:, :2] - center):
            if 1 <= x <= width - 1 and 1 <= y <= height - 1 and all(
                math.dist((x, y), other[:2]) > 4 for other in extra
            ):
                extra.append((x, y, ring_z))
    if shoulders is not None:
        shoulder_points = np.clip(np.asarray(shoulders, dtype=np.float64), 1, [width - 1, height - 1])
        extra = [
            point for point in extra
            if min(math.dist(point[:2], s) for s in shoulder_points) > SHOULDER_CLEARANCE
        ]
    ring_count = len(extra)
    if shoulders is not None:
        extra += [(float(x), float(y), 0.0) for x, y in shoulder_points]
    shoulder_count = 0 if shoulders is None else 2

    # The picture's border stays still, so the background doesn't move.
    xs = np.linspace(0, width, BORDER_STEPS + 1)
    ys = np.linspace(0, height, BORDER_STEPS + 1)
    border = {(float(x), 0.0) for x in xs} | {(float(x), float(height)) for x in xs}
    border |= {(0.0, float(y)) for y in ys} | {(float(width), float(y)) for y in ys}
    extra += [(x, y, 0.0) for x, y in sorted(border)]

    points = np.vstack([face, np.array(extra, dtype=np.float64)])
    ring = np.arange(NUM_FACE_POINTS, NUM_FACE_POINTS + ring_count)
    shoulder_indices = np.arange(NUM_FACE_POINTS + ring_count, NUM_FACE_POINTS + ring_count + shoulder_count)
    border_start = NUM_FACE_POINTS + ring_count + shoulder_count

    outside = list(topo.FACE_OVAL) + list(range(NUM_FACE_POINTS, len(points)))
    oval_polygon = points[list(topo.FACE_OVAL), :2]
    triangles += [
        t for t in delaunay(points, outside)
        if not _inside(oval_polygon, points[list(t), :2].mean(axis=0))
    ]
    return AvatarMesh(
        width=int(width),
        height=int(height),
        points=points,
        triangles=np.array(triangles, dtype=np.int32),
        ring=ring,
        shoulders=shoulder_indices,
        border_start=border_start,
        mouth_open=bool(mouth_open),
    )


# ----- smoothing -----------------------------------------------------------------


class OneEuroFilter:
    """Jitter filter for landmarks: smooth when still, responsive when moving.

    Casiez et al., "1€ Filter" (CHI 2012), applied to every coordinate at once.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._value: np.ndarray | None = None
        self._speed: np.ndarray | None = None
        self._time = 0.0

    @staticmethod
    def _alpha(dt: float, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value: np.ndarray, now: float) -> np.ndarray:
        value = np.asarray(value, dtype=np.float64)
        if self._value is None:
            self._value, self._speed, self._time = value.copy(), np.zeros_like(value), now
            return self._value.copy()
        dt = max(now - self._time, 1e-3)
        speed = (value - self._value) / dt
        a_speed = self._alpha(dt, self.d_cutoff)
        self._speed = a_speed * speed + (1 - a_speed) * self._speed
        cutoff = self.min_cutoff + self.beta * np.abs(self._speed)
        a = self._alpha(dt, cutoff)
        self._value = a * value + (1 - a) * self._value
        self._time = now
        return self._value.copy()


# ----- the puppet ----------------------------------------------------------------


def _region_indices() -> list[tuple[np.ndarray, tuple[int, int]]]:
    """Face regions rescaled separately, with the two points that measure their size."""
    left_eye = np.array(topo.LEFT_EYE + topo.LEFT_IRIS)
    right_eye = np.array(topo.RIGHT_EYE + topo.RIGHT_IRIS)
    lips = np.array(topo.INNER_LIPS + topo.OUTER_LIPS)
    return [(left_eye, (263, 362)), (right_eye, (33, 133)), (lips, topo.MOUTH_CORNERS)]


@dataclass
class _Mapping:
    """How the user's neutral face lines up with the avatar's."""

    scale: float
    rotation: np.ndarray
    user_center: np.ndarray
    avatar_center: np.ndarray
    region_scale: np.ndarray  # (478,) extra expression scale per point
    max_delta: float
    dead_zone: float


class Puppet:
    """Turns the user's face points into avatar mesh positions, frame by frame."""

    def __init__(
        self,
        mesh: AvatarMesh | None = None,
        expression: float = 1.0,
        head: float = 1.0,
        smoothing: bool = True,
    ) -> None:
        self.mesh = mesh
        self.expression = expression
        self.head = head
        self.filter = OneEuroFilter() if smoothing else None
        self.shoulder_filter = OneEuroFilter() if smoothing else None
        self.user_neutral: np.ndarray | None = None
        self.shoulder_neutral: np.ndarray | None = None
        self.face_in_view = False
        self._samples: list[np.ndarray] = []
        self._calibration_started: float | None = None
        self._shoulder_samples: list[np.ndarray] = []
        self._shoulders_started: float | None = None
        self._shoulders: np.ndarray | None = None  # this frame's (smoothed) shoulders
        self._mapping: _Mapping | None = None

    # -- state ------------------------------------------------------------------

    def set_mesh(self, mesh: AvatarMesh | None) -> None:
        self.mesh = mesh
        self._mapping = None

    def recalibrate(self) -> None:
        self.user_neutral = None
        self._samples = []
        self._calibration_started = None
        self.shoulder_neutral = None
        self._shoulder_samples = []
        self._shoulders_started = None
        self._mapping = None

    def status(self) -> str:
        if self.mesh is None:
            return "no_avatar"
        if not self.face_in_view:
            return "no_face"
        if self.user_neutral is None:
            return "calibrating"
        return "tracking"

    def calibration_progress(self, now: float) -> float:
        if self.user_neutral is not None:
            return 1.0
        if self._calibration_started is None:
            return 0.0
        return min(1.0, (now - self._calibration_started) / CALIBRATION_SECONDS)

    def neutral_positions(self) -> np.ndarray | None:
        return None if self.mesh is None else self.mesh.points[:, :2].astype(np.float32)

    # -- per frame ----------------------------------------------------------------

    def update(
        self,
        user_points: np.ndarray | None,
        now: float,
        shoulders: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Feed one frame: the user's face points (478×3 pixels, or None if no
        face) and shoulders (2×2 pixels, left then right on screen, or None).

        Returns avatar vertex positions (M×2, float32), or None without an avatar.
        """
        self._track_shoulders(shoulders, now)
        if user_points is None:
            self.face_in_view = False
            if self.filter:
                self.filter.reset()
            if self.user_neutral is None:  # calibration needs an unbroken second
                self._samples, self._calibration_started = [], None
            return self.neutral_positions()

        self.face_in_view = True
        points = np.asarray(user_points, dtype=np.float64)[:NUM_FACE_POINTS]
        if self.filter:
            points = self.filter(points, now)

        if self.user_neutral is None:
            if self._calibration_started is None:
                self._calibration_started = now
            self._samples.append(points)
            if now - self._calibration_started >= CALIBRATION_SECONDS:
                self.user_neutral = np.mean(self._samples, axis=0)
                self._samples = []
                self._mapping = None
            return self.neutral_positions()

        if self.mesh is None:
            return None
        return self._pose(points)

    def _track_shoulders(self, shoulders: np.ndarray | None, now: float) -> None:
        """Smooth the shoulders, and learn their resting place (an unbroken second)."""
        if shoulders is None:
            self._shoulders = None
            if self.shoulder_filter:
                self.shoulder_filter.reset()
            if self.shoulder_neutral is None:
                self._shoulder_samples, self._shoulders_started = [], None
            return
        points = np.asarray(shoulders, dtype=np.float64)
        if self.shoulder_filter:
            points = self.shoulder_filter(points, now)
        self._shoulders = points
        if self.shoulder_neutral is None:
            if self._shoulders_started is None:
                self._shoulders_started = now
            self._shoulder_samples.append(points)
            if now - self._shoulders_started >= CALIBRATION_SECONDS:
                self.shoulder_neutral = np.mean(self._shoulder_samples, axis=0)
                self._shoulder_samples = []

    def _get_mapping(self) -> _Mapping:
        if self._mapping is None:
            user = self.user_neutral
            avatar = self.mesh.points[:NUM_FACE_POINTS]
            stable = list(STABLE_POINTS)
            scale, rotation, _ = fit_similarity(user[stable], avatar[stable])
            region_scale = np.ones(NUM_FACE_POINTS)
            for indices, (a, b) in _region_indices():
                user_size = np.linalg.norm(user[a] - user[b]) * scale
                avatar_size = np.linalg.norm(avatar[a] - avatar[b])
                if user_size > 1e-6:
                    region_scale[indices] = np.clip(avatar_size / user_size, *REGION_SCALE_LIMITS)
            oval = avatar[list(topo.FACE_OVAL), :2]
            face_width = float(oval[:, 0].max() - oval[:, 0].min())
            self._mapping = _Mapping(
                scale=scale,
                rotation=rotation,
                user_center=user[stable].mean(axis=0),
                avatar_center=avatar[stable].mean(axis=0),
                region_scale=region_scale,
                max_delta=0.6 * face_width,
                dead_zone=DEAD_ZONE_SHARE * face_width,
            )
        return self._mapping

    def _pose(self, points: np.ndarray) -> np.ndarray:
        mapping = self._get_mapping()
        neutral = self.user_neutral
        stable = list(STABLE_POINTS)

        # Head pose: points ≈ c + d + s·R·(neutral - c), pivoting on the upper face.
        scale, rotation, _ = fit_similarity(neutral[stable], points[stable])
        center = mapping.user_center
        shift = points[stable].mean(axis=0) - center

        # Expression: what's left after undoing the head pose, in the neutral frame.
        expression = ((points - center - shift) @ rotation) / scale + center - neutral

        # Into avatar proportions and orientation.
        delta = mapping.scale * (expression @ mapping.rotation.T)
        delta *= (mapping.region_scale * self.expression)[:, None]
        lengths = np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-9)
        # Ignore tiny changes (tracking noise), and cap glitches.
        kept = np.clip(lengths - mapping.dead_zone, 0.0, mapping.max_delta)
        delta *= kept / lengths

        result = self.mesh.points.copy()
        result[:NUM_FACE_POINTS] += delta

        # Head pose, scaled by the head-movement strength, applied around the avatar's head.
        strength = self.head
        rotation_vector = cv2.Rodrigues(rotation)[0].ravel() * strength
        head_rotation = cv2.Rodrigues(rotation_vector)[0]
        avatar_rotation = mapping.rotation @ head_rotation @ mapping.rotation.T
        head_scale = scale ** (strength * HEAD_SCALE_SHARE)
        head_shift = mapping.scale * (shift * strength * HEAD_SHIFT_SHARE) @ mapping.rotation.T
        moving = np.concatenate([np.arange(NUM_FACE_POINTS), self.mesh.ring])
        c = mapping.avatar_center
        result[moving] = c + head_scale * (result[moving] - c) @ avatar_rotation.T + head_shift

        # Shoulders: follow yours, if both pictures have them.
        if self.mesh.shoulders.size and self.shoulder_neutral is not None and self._shoulders is not None:
            moved = self._shoulders - self.shoulder_neutral  # user pixels, 2D
            flat = mapping.rotation[:2, :2]
            avatar_moved = mapping.scale * (moved * SHOULDER_SHIFT_SHARE * strength) @ flat.T
            result[self.mesh.shoulders, :2] += avatar_moved
        return result[:, :2].astype(np.float32)

"""Drawing on preview frames: landmarks, fire and shake effects, placeholders."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np


SHAKE_SECONDS = 0.9
PRIMARY_COLOR = (90, 210, 120)  # BGR
SECONDARY_COLOR = (150, 150, 150)
FACE_COLOR = (235, 200, 140)  # BGR, light blue
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def draw_hands(frame, hands: Sequence[Sequence[object]], primary: int | None) -> None:
    height, width = frame.shape[:2]
    for index, hand in enumerate(hands):
        color = PRIMARY_COLOR if index == primary else SECONDARY_COLOR
        points = [(int(p.x * width), int(p.y * height)) for p in hand]
        for start, end in HAND_CONNECTIONS:
            if end < len(points):
                cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)


def draw_face(frame, points, shoulders=None) -> None:
    """Outline the tracked face (eyes, brows, lips, face edge) and shoulders on the preview."""
    import face_topology as topo

    for loop in (topo.FACE_OVAL, topo.LEFT_EYE, topo.RIGHT_EYE, topo.INNER_LIPS, topo.OUTER_LIPS):
        outline = np.array([points[i][:2] for i in loop], dtype=np.int32)
        cv2.polylines(frame, [outline], True, FACE_COLOR, 1, cv2.LINE_AA)
    for index in topo.LEFT_EYEBROW + topo.RIGHT_EYEBROW + (topo.LEFT_IRIS[0], topo.RIGHT_IRIS[0]):
        x, y = points[index][:2]
        cv2.circle(frame, (int(x), int(y)), 2, FACE_COLOR, -1, cv2.LINE_AA)
    if shoulders is not None:
        for x, y in shoulders:
            cv2.circle(frame, (int(x), int(y)), 7, FACE_COLOR, 2, cv2.LINE_AA)


def draw_effects(frame, fire_active: bool, shake_started: float, now: float):
    height, width = frame.shape[:2]
    if fire_active:
        overlay = frame.copy()
        base_y = height - 1
        flame_count = max(5, width // 70)
        for index in range(flame_count):
            center_x = int(width * (index + 0.5) / flame_count)
            sway = math.sin(now * 5.0 + index * 2.1)
            flame_height = int(
                height * (0.19 + 0.1 * (0.5 + 0.5 * math.sin(now * 7 + index)))
            )
            half_width = max(8, width // (flame_count * 2))
            tip_x = int(center_x + sway * half_width * 0.55)
            outline = np.array(
                [
                    (center_x - half_width, base_y),
                    (center_x - half_width // 2, base_y - flame_height // 2),
                    (tip_x, base_y - flame_height),
                    (center_x + half_width // 2, base_y - flame_height // 3),
                    (center_x + half_width, base_y),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [outline], (15, 75, 245))
            cv2.ellipse(
                overlay,
                (center_x, base_y - max(4, flame_height // 4)),
                (max(4, half_width // 2), max(8, flame_height // 2)),
                0, 180, 360, (0, 155, 255), -1,
            )
            cv2.ellipse(
                overlay,
                (center_x, base_y - max(3, flame_height // 5)),
                (max(3, half_width // 4), max(6, flame_height // 3)),
                0, 180, 360, (0, 225, 255), -1,
            )
        frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    elapsed = now - shake_started
    if 0 <= elapsed < SHAKE_SECONDS:
        strength = 12 * (1 - elapsed / SHAKE_SECONDS)
        offset_x = int(math.sin(elapsed * 2 * math.pi * 9) * strength)
        transform = np.float32([[1, 0, offset_x], [0, 1, 0]])
        frame = cv2.warpAffine(
            frame, transform, (width, height), borderMode=cv2.BORDER_REFLECT
        )
    return frame


def placeholder_jpeg(message: str, width: int = 640, height: int = 480) -> bytes:
    frame = np.full((height, width, 3), (43, 33, 23), dtype=np.uint8)  # BGR of --ink
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), _ = cv2.getTextSize(message, font, 0.8, 2)
    cv2.putText(
        frame,
        message,
        ((width - text_width) // 2, (height + text_height) // 2),
        font, 0.8, (200, 196, 190), 2, cv2.LINE_AA,
    )
    return encode_jpeg(frame)


def encode_jpeg(frame, quality: int = 80) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode a preview frame.")
    return buffer.tobytes()

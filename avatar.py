"""Avatar pictures: checking uploads, finding the face, separating the background,
saving and loading."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from avatar_logic import NUM_FACE_POINTS, AvatarMesh, build_avatar_mesh


FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite"
)
SEGMENTER_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
POSE_MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
# LaMa ("Resolution-robust Large Mask Inpainting", Apache-2.0), exported to ONNX.
INPAINT_MODEL_URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
INPAINT_MODEL_SHA256 = "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6"
INPAINT_SIZE = 512  # the model's fixed input size
# Bump when the way layers are made improves; saved avatars are then redone.
LAYERS_VERSION = 2
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12  # MediaPipe pose landmark numbers
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_SIDE = 1024
IMAGE_NAME = "avatar.png"
POINTS_NAME = "avatar.json"
# The picture split in two: the person (warped) and the background (kept still).
LAYER_FILES = {
    "original": IMAGE_NAME,
    "person": "person.png",
    "background": "background.png",
}


class AvatarError(ValueError):
    """A problem with an uploaded picture, worded for the user."""


def prepare_image(data: bytes) -> np.ndarray:
    """Decode an uploaded picture into BGRA, at most MAX_SIDE pixels on its long side."""
    if not data:
        raise AvatarError("Choose a picture to upload.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise AvatarError("That picture is larger than 15 MB. Use a smaller file.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise AvatarError("That file isn't a picture Eye Catcher can read. Use a PNG, JPEG or WebP file.")
    if image.dtype != np.uint8:
        image = (image / 257).astype(np.uint8) if image.dtype == np.uint16 else image.astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    elif image.shape[2] != 4:
        raise AvatarError("That picture has an unusual color format. Save it as a PNG or JPEG and try again.")
    height, width = image.shape[:2]
    if min(height, width) < 64:
        raise AvatarError("That picture is too small. Use one at least 64 pixels on each side.")
    scale = MAX_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    return image


def _flatten_on_white(bgra: np.ndarray) -> np.ndarray:
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255
    rgb = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb * alpha + 255 * (1 - alpha)).astype(np.uint8)


def detect_face_points(bgra: np.ndarray, model_path: Path) -> np.ndarray:
    """The 478 face points (pixels; z in the same scale as x) of the picture's face."""
    import mediapipe as mp  # Heavy; only needed here and in the camera thread.

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=2,
        min_face_detection_confidence=0.4,
    )
    rgb = _flatten_on_white(bgra)
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        raise AvatarError(
            "No face found in that picture. Use one with a single clear, mostly front-facing "
            "face. Cartoon and animal avatars need the point editor, which isn't built yet."
        )
    height, width = bgra.shape[:2]

    def to_pixels(face):
        return np.array([[p.x * width, p.y * height, p.z * width] for p in face], dtype=np.float64)

    faces = [to_pixels(face) for face in result.face_landmarks]
    # Several faces: use the biggest one.
    return max(faces, key=lambda f: np.ptp(f[:, 0]) * np.ptp(f[:, 1]))


# ----- background separation ---------------------------------------------------


def person_mask(bgra: np.ndarray, model_path: Path) -> np.ndarray:
    """How sure the segmenter is that each pixel is part of the person (0..1).

    Uses MediaPipe's multiclass selfie segmenter: hair, skin, clothes and
    accessories all count as the person; only its "background" class doesn't.
    """
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=_flatten_on_white(bgra))
        )
    background = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
    height, width = bgra.shape[:2]
    if background.shape != (height, width):
        background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    # A transparent pixel in the upload is never part of the person.
    return np.clip(1.0 - background, 0.0, 1.0) * (bgra[:, :, 3].astype(np.float32) / 255)


def _push_pull(premultiplied: np.ndarray, weight: np.ndarray) -> np.ndarray:
    height, width = weight.shape
    if min(height, width) <= 2:
        total = max(float(weight.sum()), 1e-6)
        mean = premultiplied.reshape(-1, premultiplied.shape[2]).sum(axis=0) / total
        return np.broadcast_to(mean, premultiplied.shape).astype(np.float32).copy()
    coarse = _push_pull(
        np.atleast_3d(cv2.pyrDown(premultiplied)), cv2.pyrDown(weight)
    )
    upsampled = np.atleast_3d(cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR))
    own = premultiplied / np.maximum(weight, 1e-6)[:, :, None]
    trust = np.clip(weight, 0.0, 1.0)[:, :, None]
    return own * trust + upsampled * (1.0 - trust)


def fill_holes(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Fill pixels whose weight is 0 with a smooth blend of their surroundings.

    "Push-pull": average the known pixels at ever coarser scales, then fill
    each hole from the coarsest scale that has data for it. Primitive, but fast
    and seamless: holes get a soft wash of the nearby colours.
    """
    values = np.atleast_3d(values.astype(np.float32))
    weight = weight.astype(np.float32)
    if float(weight.sum()) < 1e-6:
        return np.zeros_like(values)
    return _push_pull(values * weight[:, :, None], weight)


def inpaint_box(hole: np.ndarray, context: float = 0.25) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) around the hole plus some surroundings, inside the picture."""
    height, width = hole.shape
    ys, xs = np.nonzero(hole)
    pad_x = int((xs.max() - xs.min() + 1) * context) + 16
    pad_y = int((ys.max() - ys.min() + 1) * context) + 16
    return (
        max(0, int(xs.min()) - pad_x),
        max(0, int(ys.min()) - pad_y),
        min(width, int(xs.max()) + pad_x + 1),
        min(height, int(ys.max()) + pad_y + 1),
    )


def make_inpainter(model_path: Path) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """An AI inpainter: (BGR picture, hole mask) -> picture with the hole filled.

    Runs the LaMa model on the CPU. It sees a square 512-pixel view of the hole
    and its surroundings, and invents matching background (texture, edges,
    objects) instead of a blur.
    """
    import onnxruntime  # Imported lazily: only needed when a picture is uploaded.

    session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def inpaint(bgr: np.ndarray, hole: np.ndarray) -> np.ndarray:
        if not hole.any():
            return bgr.copy()
        x0, y0, x1, y1 = inpaint_box(hole)
        crop = bgr[y0:y1, x0:x1]
        crop_hole = hole[y0:y1, x0:x1].astype(np.float32)
        size = (INPAINT_SIZE, INPAINT_SIZE)
        image = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(crop_hole, size, interpolation=cv2.INTER_LINEAR) > 0.01).astype(np.float32)
        result = session.run(None, {
            "image": (image.astype(np.float32) / 255).transpose(2, 0, 1)[None],
            "mask": mask[None, None],
        })[0][0].transpose(1, 2, 0)
        if result.max() <= 1.5:  # some exports give 0..1, others 0..255
            result = result * 255
        result = cv2.cvtColor(np.clip(result, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        result = cv2.resize(result, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        filled = bgr.copy()
        region = filled[y0:y1, x0:x1]
        region[crop_hole > 0] = result[crop_hole > 0]
        return filled

    return inpaint


def find_shoulders(bgra: np.ndarray, model_path: Path) -> np.ndarray | None:
    """The two shoulder points (pixels, sorted left to right), or None if not visible."""
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=_flatten_on_white(bgra))
        )
    height, width = bgra.shape[:2]
    return shoulders_from_pose(result.pose_landmarks, width, height)


def shoulders_from_pose(poses, width: int, height: int, min_visibility: float = 0.5) -> np.ndarray | None:
    """Shoulder points from MediaPipe pose landmarks, sorted left to right on screen."""
    if not poses:
        return None
    points = []
    for index in (LEFT_SHOULDER, RIGHT_SHOULDER):
        landmark = poses[0][index]
        visibility = getattr(landmark, "visibility", 1.0)
        if visibility is not None and visibility < min_visibility:
            return None
        x, y = landmark.x * width, landmark.y * height
        if not (0 <= x <= width and 0 <= y <= height):
            return None
        points.append((x, y))
    return np.array(sorted(points), dtype=np.float64)


def split_layers(
    bgra: np.ndarray,
    mask: np.ndarray,
    inpaint: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a picture into the person (transparent elsewhere) and a filled-in background.

    ``inpaint`` invents the background behind the person (see make_inpainter);
    without it, the hole gets a soft blend of the surrounding colours.
    """
    alpha = bgra[:, :, 3].astype(np.float32) / 255

    # Person: a crisp but anti-aliased edge around the segmenter's 50% line.
    person = np.clip((mask - 0.35) / 0.3, 0.0, 1.0)
    person = cv2.GaussianBlur(person, (0, 0), 0.8)
    person_layer = bgra.copy()
    person_layer[:, :, 3] = np.round(alpha * person * 255).astype(np.uint8)

    # Background: guess what's behind the person from the surroundings. The
    # guess ignores a margin around the person, so hair and clothes colours at
    # the edge don't bleed into it.
    height, width = mask.shape
    margin = max(5, int(max(height, width) * 0.025)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
    removed = cv2.dilate((mask > 0.2).astype(np.uint8), kernel).astype(np.float32)
    keep = 1.0 - removed
    guess = fill_holes(bgra[:, :, :3], keep * alpha)
    if inpaint is not None:
        guess = inpaint(bgra[:, :, :3].copy(), removed.astype(np.uint8)).astype(np.float32)
    guess_alpha = fill_holes(alpha, keep)[:, :, 0]

    # Use the guess only where the person layer covers something, so no outline
    # of the person is left behind when they move. Everywhere the person layer
    # is fully transparent, keep the real picture: at rest, the two layers
    # together then look exactly like the upload, with no glow at the edge.
    under = (person > 0.02).astype(np.float32)
    colour = bgra[:, :, :3].astype(np.float32) * (1 - under[:, :, None]) + guess * under[:, :, None]
    plate_alpha = alpha * (1 - under) + guess_alpha * under
    background = np.dstack([
        np.clip(colour, 0, 255).astype(np.uint8),
        np.round(np.clip(plate_alpha, 0, 1) * 255).astype(np.uint8),
    ])
    return person_layer, background


# ----- saving and loading ---------------------------------------------------------


@dataclass(frozen=True)
class SavedAvatar:
    mesh: AvatarMesh
    version: int
    has_layers: bool  # the person/background split exists
    up_to_date: bool  # made with the current layer method, shoulders looked for


def _write(folder: Path, name: str, content: bytes) -> None:
    temporary = folder / f"{name}.tmp"
    temporary.write_bytes(content)
    os.replace(temporary, folder / name)


def _png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise AvatarError("Couldn't save that picture. Try a different file.")
    return data.tobytes()


def save_avatar(
    folder: Path,
    bgra: np.ndarray,
    points: np.ndarray,
    layers: tuple[np.ndarray, np.ndarray] | None = None,
    shoulders: np.ndarray | None = None,
) -> int:
    """Save the picture, its face points, layers and shoulders; returns the version."""
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder, IMAGE_NAME, _png(bgra))
    height, width = bgra.shape[:2]
    return _save_details(folder, width, height, points, layers, shoulders)


def update_avatar(
    folder: Path,
    layers: tuple[np.ndarray, np.ndarray] | None,
    shoulders: np.ndarray | None,
) -> int:
    """Redo the saved avatar's layers and shoulders; returns its new version."""
    details = json.loads((folder / POINTS_NAME).read_text(encoding="utf-8"))
    return _save_details(
        folder, int(details["width"]), int(details["height"]),
        np.array(details["points"], dtype=np.float64), layers, shoulders,
    )


def _save_details(folder, width, height, points, layers, shoulders) -> int:
    if layers is None:
        for layer in ("person", "background"):  # don't keep a previous picture's layers
            (folder / LAYER_FILES[layer]).unlink(missing_ok=True)
    else:
        _write(folder, LAYER_FILES["person"], _png(layers[0]))
        _write(folder, LAYER_FILES["background"], _png(layers[1]))
    version = int(time.time() * 1000)
    details = {
        "version": version,
        "width": width,
        "height": height,
        "points": np.round(points, 3).tolist(),
        "shoulders": None if shoulders is None else np.round(shoulders, 2).tolist(),
        "layers_version": LAYERS_VERSION if layers is not None else 0,
    }
    _write(folder, POINTS_NAME, json.dumps(details).encode())
    return version


def has_layers(folder: Path) -> bool:
    return all((folder / LAYER_FILES[layer]).exists() for layer in ("person", "background"))


def load_avatar(folder: Path) -> SavedAvatar | None:
    """The saved avatar, or None if there isn't a valid one."""
    try:
        details = json.loads((folder / POINTS_NAME).read_text(encoding="utf-8"))
        points = np.array(details["points"], dtype=np.float64)
        if points.shape != (NUM_FACE_POINTS, 3) or not (folder / IMAGE_NAME).exists():
            return None
        shoulders = details.get("shoulders")
        shoulders = np.array(shoulders, dtype=np.float64) if shoulders else None
        if shoulders is not None and shoulders.shape != (2, 2):
            shoulders = None
        mesh = build_avatar_mesh(
            points, int(details["width"]), int(details["height"]), shoulders=shoulders
        )
        layered = has_layers(folder)
        up_to_date = (
            "shoulders" in details
            and layered
            and details.get("layers_version") == LAYERS_VERSION
        )
        return SavedAvatar(mesh, int(details["version"]), layered, up_to_date)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_original(folder: Path) -> np.ndarray:
    image = cv2.imread(str(folder / IMAGE_NAME), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise AvatarError("The saved avatar picture couldn't be read.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


def layer_path(folder: Path, layer: str) -> Path | None:
    """File for a layer name from a URL; None for anything not on the list."""
    name = LAYER_FILES.get(layer)
    return folder / name if name else None

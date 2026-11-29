"""Camera + MediaPipe worker thread. Owns all live state; the web UI reads snapshots."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import threading
import time
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import avatar
import cameras
import config
from actions import EFFECT, KEYS, NONE, Action
from avatar_logic import Puppet
from controller import GestureController, Observation, Outcome
from effects import draw_effects, draw_face, draw_hands, encode_jpeg, placeholder_jpeg
from gesture_logic import (
    RECOGNIZER_CATEGORIES,
    TRIGGERS,
    classify_gesture,
    combine_readings,
    gesture_from_category,
    select_primary_hand,
)
from virtualcam import VirtualCamera


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)
MODEL_SHA256 = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
LOG_SIZE = 40


@dataclass(frozen=True)
class LogEntry:
    time: str
    message: str
    level: str  # "info", "action", "warn" or "error"


def _name(gesture: str | None) -> str:
    return TRIGGERS[gesture] if gesture in TRIGGERS else "no gesture"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path: Path, url: str = MODEL_URL, sha256: str = MODEL_SHA256) -> None:
    """Download the model if missing, and refuse a file whose hash doesn't match."""
    if path.exists() and _sha256(path) == sha256:
        return
    temporary = path.with_suffix(".download")
    request = urllib.request.Request(url, headers={"User-Agent": "EyeCatcher/2.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary.open("wb") as file:
                while chunk := response.read(64 * 1024):
                    file.write(chunk)
        if _sha256(temporary) != sha256:
            raise RuntimeError(
                f"The downloaded {path.stem.replace('_', ' ')} model doesn't match the "
                "expected file. Check your connection and try again."
            )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _open_camera(index: int):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Camera {index} didn't open. Check that it's connected, close other apps "
            "using the camera, and check Windows camera privacy settings."
        )
    return capture


class GestureEngine:
    def __init__(
        self,
        settings: config.Settings,
        settings_path: Path,
        model_path: Path,
        face_model_path: Path | None = None,
        avatar_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.settings_path = settings_path
        self.model_path = model_path
        self.face_model_path = face_model_path or model_path.with_name("face_landmarker.task")
        self.segmenter_path = model_path.with_name("selfie_multiclass_256x256.tflite")
        self.pose_model_path = model_path.with_name("pose_landmarker_lite.task")
        self.inpaint_model_path = model_path.with_name("lama_fp32.onnx")
        self._inpainter = None  # loaded on first use (a 200 MB model)
        self.avatar_dir = avatar_dir or model_path.with_name("avatars")
        self.video_source: Path | None = None  # play a file instead of a camera (testing)
        self.controller = GestureController(settings.mappings)

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="action")
        self._running_action: Future | None = None
        self.closed = False

        self.camera_state = "stopped"  # "stopped", "starting", "running", "error"
        self.gesture: str | None = None
        self.hand_count = 0
        self.diagnostic = ""  # what the model and finger rules each see
        self.fire_active = False
        self.shake_started = float("-inf")
        self.log: deque[LogEntry] = deque(maxlen=LOG_SIZE)
        self._jpeg = placeholder_jpeg("Camera is off")
        self._input_name = ""  # name of the camera being read, if known
        self._frame_seq = 0

        # Avatar: face tracking runs only while an Avatar tab is streaming.
        self.face_subscribers = 0
        self.avatar_notice: tuple[str, str] | None = None  # (message, level)
        self._avatar_frame: tuple[int, bytes] = (0, b"")
        self._avatar_positions: np.ndarray | None = None
        saved = avatar.load_avatar(self.avatar_dir)
        self.avatar_version = saved.version if saved else 0
        self.avatar_layers = bool(saved and saved.has_layers)
        self.puppet = Puppet(
            saved.mesh if saved else None,
            expression=settings.avatar_expression,
            head=settings.avatar_head,
        )
        if saved is not None:
            self._publish_avatar(self.puppet.neutral_positions())
            if not saved.up_to_date:  # saved by an older version: redo layers and shoulders
                threading.Thread(target=self._upgrade_avatar, name="avatar-upgrade", daemon=True).start()

        # Cameras by name. The saved choice is looked up by name, because
        # Windows renumbers cameras when one is plugged in or out.
        self.camera_list: list[cameras.CameraDevice] = []
        self.refresh_cameras()
        self.virtual_camera = VirtualCamera(
            self.avatar_render_state, self.avatar_dir, self.add_log, self.add_face_subscriber
        )

    # ----- state for the UI -------------------------------------------------

    def add_log(self, message: str, level: str = "info") -> None:
        with self._lock:
            self.log.appendleft(LogEntry(time.strftime("%H:%M:%S"), message, level))

    def latest_frame(self) -> tuple[int, bytes]:
        with self._lock:
            return self._frame_seq, self._jpeg

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            gesture = self.gesture
            action = self.controller.action_for(gesture) if gesture else None
            return {
                "camera_state": self.camera_state,
                "camera_index": self._selected_camera(),
                "camera_name": self.settings.camera_name,
                "cameras": tuple(cameras.camera_labels(self.camera_list)),
                "virtual_camera": {
                    "state": self.virtual_camera.state,
                    "device": self._selected_output_name(),
                    "devices": tuple(output.name for output in self._outputs()),
                    "error": self.virtual_camera.error,
                },
                "recognizer": self.settings.recognizer,
                "armed": self.controller.armed,
                "gesture": gesture,
                "gesture_label": TRIGGERS.get(gesture) if gesture else None,
                "hand_count": self.hand_count,
                "diagnostic": self.diagnostic,
                "avatar": {
                    "status": self.puppet.status(),
                    "version": self.avatar_version,
                    "calibration": round(self.puppet.calibration_progress(now) * 20) / 20,
                    "expression": self.settings.avatar_expression,
                    "head": self.settings.avatar_head,
                    "separate": self.settings.avatar_separate,
                    "layers": self.avatar_layers,
                    "tracking_on": self.face_subscribers > 0,
                    "notice": self.avatar_notice,
                },
                "action": action,
                "progress": round(self.controller.hold.progress(now) * 20) / 20 if gesture else 0.0,
                "mappings": dict(self.controller.mappings),
                "log": tuple(self.log),
            }

    # ----- settings ---------------------------------------------------------

    def set_armed(self, armed: bool) -> None:
        with self._lock:
            if self.controller.armed == armed:
                return
            self.controller.armed = armed
        self.add_log("Actions on." if armed else "Actions off.", "warn" if armed else "info")

    def set_mapping(self, trigger: str, action_id: str) -> str | None:
        """Returns an error message, or None on success."""
        problem = config.mapping_problem(trigger, action_id)
        if problem:
            return problem
        with self._lock:
            self.controller.mappings[trigger] = action_id
            self.settings.mappings[trigger] = action_id
            self.controller.hold.reset()
        self._save()
        return None

    def set_recognizer(self, recognizer: str) -> None:
        if recognizer not in config.RECOGNIZERS:
            return
        with self._lock:
            self.settings.recognizer = recognizer
        self._save()
        self.add_log(f"Recognition: {config.RECOGNIZERS[recognizer]}.")

    def _save(self) -> None:
        try:
            with self._lock:
                config.save_settings(self.settings, self.settings_path)
        except OSError as exc:
            self.add_log(f"Settings weren't saved: {exc}", "error")

    # ----- avatar -------------------------------------------------------------

    def _publish_avatar(self, positions: np.ndarray | None) -> None:
        if positions is None:
            return
        positions = np.array(positions, dtype="<f4")  # a copy the caller can't change
        data = positions.tobytes()
        with self._lock:
            self._avatar_frame = (self._avatar_frame[0] + 1, data)
            self._avatar_positions = positions

    def avatar_frame(self) -> tuple[int, int, str]:
        """(frame number, avatar version, base64 little-endian float32 vertex positions)."""
        with self._lock:
            seq, data = self._avatar_frame
            return seq, self.avatar_version, base64.b64encode(data).decode("ascii")

    def avatar_render_state(self):
        """What the virtual camera needs to draw the avatar (see virtualcam.AvatarState)."""
        with self._lock:
            return (
                self._avatar_frame[0],
                self.avatar_version,
                self.puppet.mesh,
                self._avatar_positions,
                self.settings.avatar_separate,
            )

    def avatar_mesh_json(self) -> dict:
        with self._lock:
            mesh = self.puppet.mesh
            if mesh is None:
                return {"hasAvatar": False, "version": self.avatar_version}
            return {**mesh.to_json(self.avatar_version), "layers": self.avatar_layers}

    def avatar_layer_path(self, layer: str) -> Path | None:
        return avatar.layer_path(self.avatar_dir, layer)

    def _get_inpainter(self):
        """The AI background filler, or None if it can't be loaded (then: a blur)."""
        if self._inpainter is None:
            try:
                if not self.inpaint_model_path.exists():
                    self.add_log("Downloading the background fill model (about 200 MB, once)...")
                ensure_model(self.inpaint_model_path, avatar.INPAINT_MODEL_URL, avatar.INPAINT_MODEL_SHA256)
                self._inpainter = avatar.make_inpainter(self.inpaint_model_path)
            except Exception as exc:
                self.add_log(f"Background fill model unavailable, using a blur instead: {exc}", "warn")
                return None
        return self._inpainter

    def _make_layers(self, image: np.ndarray):
        """Split the picture into person and background, or None if that fails."""
        try:
            ensure_model(self.segmenter_path, avatar.SEGMENTER_URL, avatar.SEGMENTER_SHA256)
            mask = avatar.person_mask(image, self.segmenter_path)
            self._set_notice("Filling in the background behind the person (about 15 seconds)...")
            return avatar.split_layers(image, mask, self._get_inpainter())
        except Exception as exc:  # The avatar still works without it.
            self.add_log(f"Couldn't separate the avatar from its background: {exc}", "warn")
            return None

    def _find_shoulders(self, image: np.ndarray):
        try:
            ensure_model(self.pose_model_path, avatar.POSE_MODEL_URL, avatar.POSE_MODEL_SHA256)
            return avatar.find_shoulders(image, self.pose_model_path)
        except Exception as exc:  # The avatar still works without them.
            self.add_log(f"Couldn't look for the avatar's shoulders: {exc}", "warn")
            return None

    def _set_notice(self, message: str | None, level: str = "info") -> None:
        with self._lock:
            self.avatar_notice = (message, level) if message else None

    def _upgrade_avatar(self) -> None:
        """Redo a saved avatar's layers and shoulders with the current methods."""
        self.add_log("Updating your avatar: better background fill and shoulders...")
        self._set_notice("Updating your avatar's background and shoulders...")
        try:
            image = avatar.load_original(self.avatar_dir)
            shoulders = self._find_shoulders(image)
            layers = self._make_layers(image)
            avatar.update_avatar(self.avatar_dir, layers, shoulders)
            loaded = avatar.load_avatar(self.avatar_dir)
        except (OSError, ValueError, KeyError) as exc:
            self.add_log(f"Couldn't update the avatar: {exc}", "warn")
            self._set_notice(None)
            return
        if loaded is None:
            self._set_notice(None)
            return
        with self._lock:
            self.puppet.set_mesh(loaded.mesh)
            self.avatar_version = loaded.version
            self.avatar_layers = loaded.has_layers
            self.avatar_notice = None
        self._publish_avatar(self.puppet.neutral_positions())  # tells browsers to reload
        self.add_log("Avatar updated.")

    def add_face_subscriber(self, delta: int) -> None:
        with self._lock:
            self.face_subscribers = max(0, self.face_subscribers + delta)

    def set_avatar_from_upload(self, data: bytes) -> str | None:
        """Check, analyse and save an uploaded picture. Blocks; run it off the event loop.

        Returns an error message for the user, or None on success.
        """
        try:
            image = avatar.prepare_image(data)
            ensure_model(self.face_model_path, avatar.FACE_MODEL_URL, avatar.FACE_MODEL_SHA256)
            points = avatar.detect_face_points(image, self.face_model_path)
            if not self.segmenter_path.exists():
                self.add_log("Downloading the background separation model (about 16 MB)...")
            shoulders = self._find_shoulders(image)
            layers = self._make_layers(image)
            avatar.save_avatar(self.avatar_dir, image, points, layers, shoulders)
            loaded = avatar.load_avatar(self.avatar_dir)
            if loaded is None:
                raise avatar.AvatarError("The picture was saved but couldn't be read back. Try again.")
        except avatar.AvatarError as exc:
            message = str(exc)
        except (OSError, RuntimeError) as exc:
            message = f"Couldn't use that picture: {exc}"
        else:
            with self._lock:
                self.puppet.set_mesh(loaded.mesh)
                self.avatar_version = loaded.version
                self.avatar_layers = loaded.has_layers
                self.avatar_notice = None
            self._publish_avatar(self.puppet.neutral_positions())
            self.add_log("New avatar picture ready.")
            return None
        with self._lock:
            self.avatar_notice = (message, "error")
        self.add_log(message, "error")
        return message

    def recalibrate_face(self) -> None:
        with self._lock:
            self.puppet.recalibrate()
        self.add_log("Recalibrating your neutral face. Look at the camera with a relaxed face.")

    def set_avatar_settings(self, expression: float, head: float, separate: bool) -> None:
        low_e, high_e = config.AVATAR_EXPRESSION_RANGE
        low_h, high_h = config.AVATAR_HEAD_RANGE
        with self._lock:
            self.settings.avatar_expression = self.puppet.expression = min(max(expression, low_e), high_e)
            self.settings.avatar_head = self.puppet.head = min(max(head, low_h), high_h)
            self.settings.avatar_separate = bool(separate)
        self._save()

    # ----- choosing cameras ---------------------------------------------------

    def refresh_cameras(self) -> None:
        """Look again for connected cameras, virtual cameras included."""
        found = cameras.list_cameras()
        with self._lock:
            self.camera_list = found
            index = cameras.find_camera(found, self.settings.camera_index, self.settings.camera_name)
            if index is not None:
                self.settings.camera_index = index  # same camera, new number
                if not self.settings.camera_name:  # settings from before names were saved
                    self.settings.camera_name = self._camera_name(index)

    def _camera_name(self, index: int) -> str:
        return next((camera.name for camera in self.camera_list if camera.index == index), "")

    def _selected_camera(self) -> int:
        """The chosen camera's number now; -1 if it isn't connected."""
        index = cameras.find_camera(
            self.camera_list, self.settings.camera_index, self.settings.camera_name
        )
        return -1 if index is None else index

    def select_camera(self, index: int) -> None:
        with self._lock:
            choice = (index, self._camera_name(index))
            if choice == (self.settings.camera_index, self.settings.camera_name):
                return
            self.settings.camera_index, self.settings.camera_name = choice
        self._save()

    # ----- the virtual camera ---------------------------------------------------

    def _outputs(self) -> list[cameras.OutputDevice]:
        return cameras.output_devices(self.camera_list)

    def _selected_output(self) -> cameras.OutputDevice | None:
        outputs = self._outputs()
        chosen = [output for output in outputs if output.name == self.settings.virtual_camera]
        return (chosen or outputs or [None])[0]

    def _selected_output_name(self) -> str:
        output = self._selected_output()
        return output.name if output else ""

    def select_virtual_camera(self, name: str) -> None:
        with self._lock:
            if name == self.settings.virtual_camera or name not in {o.name for o in self._outputs()}:
                return
            self.settings.virtual_camera = name
        self._save()

    def start_virtual_camera(self, name: str = "") -> None:
        if name:
            self.select_virtual_camera(name)
        with self._lock:
            output = self._selected_output()
            camera_on = self.camera_state in ("starting", "running")
            reading = self._input_name
        if output is None:
            self.add_log(
                "No virtual camera found. Install OBS Studio (it includes one), "
                "then select Refresh.", "error",
            )
        elif camera_on and reading == output.name:
            self.add_log(
                f"Eye Catcher is reading from {output.name}, so it can't send to it too. "
                "Stop the camera and choose your real camera first.", "error",
            )
        else:
            self.virtual_camera.start(output)

    def stop_virtual_camera(self) -> None:
        self.virtual_camera.stop()

    # ----- camera lifecycle -------------------------------------------------

    def start(self, camera_index: int) -> None:
        with self._lock:
            if self.closed or (self._thread and self._thread.is_alive()):
                return
            name = self._camera_name(camera_index)
            sending_to = self.virtual_camera.device if self.virtual_camera.active else None
            if self.video_source is None and sending_to and name == sending_to.name:
                self.add_log(
                    f"Eye Catcher is sending the avatar to {name}, so it can't read from it "
                    "too. Choose your real camera.", "error",
                )
                return
            if (camera_index, name) != (self.settings.camera_index, self.settings.camera_name):
                self.settings.camera_index, self.settings.camera_name = camera_index, name
                self._save()
            self._input_name = "" if self.video_source is not None else name
            self._stop.clear()
            self.camera_state = "starting"
            self._thread = threading.Thread(
                target=self._run, args=(camera_index,), name="camera", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def shutdown(self) -> None:
        self.closed = True
        self._stop.set()
        self.virtual_camera.stop(wait=2)
        if self._thread:
            self._thread.join(timeout=3)
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, camera_index: int) -> None:
        capture = None
        try:
            if not self.model_path.exists():
                self.add_log("Downloading the gesture model (about 8 MB)...")
            ensure_model(self.model_path)
            if not self.face_model_path.exists():
                self.add_log("Downloading the face model (about 4 MB)...")
            ensure_model(self.face_model_path, avatar.FACE_MODEL_URL, avatar.FACE_MODEL_SHA256)
            ensure_model(self.pose_model_path, avatar.POSE_MODEL_URL, avatar.POSE_MODEL_SHA256)
            if self.video_source is not None:
                capture = cv2.VideoCapture(str(self.video_source))
                if not capture.isOpened():
                    raise RuntimeError(f"Couldn't open the video file {self.video_source.name}.")
                frame_seconds = 1 / (capture.get(cv2.CAP_PROP_FPS) or 30)
            else:
                capture = _open_camera(camera_index)
                frame_seconds = 0.0
            vision = mp.tasks.vision
            options = vision.GestureRecognizerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            face_options = vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.face_model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            pose_options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.pose_model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            with contextlib.ExitStack() as models:
                recognizer = models.enter_context(
                    vision.GestureRecognizer.create_from_options(options)
                )
                face_landmarker = models.enter_context(
                    vision.FaceLandmarker.create_from_options(face_options)
                )
                pose_landmarker = models.enter_context(
                    vision.PoseLandmarker.create_from_options(pose_options)
                )
                with self._lock:
                    self.camera_state = "running"
                self.add_log(f"{self._input_name or f'Camera {camera_index}'} started.")
                last_timestamp = 0
                next_frame = time.monotonic()
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok and self.video_source is not None:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the test video
                        ok, frame = capture.read()
                    if frame_seconds:  # play the file at its own speed
                        next_frame += frame_seconds
                        time.sleep(max(0.0, next_frame - time.monotonic()))
                        next_frame = max(next_frame, time.monotonic() - frame_seconds)
                    if not ok:
                        raise RuntimeError(
                            "The camera stopped sending frames. Check that no other app "
                            "took it over, then start it again."
                        )
                    timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
                    last_timestamp = timestamp
                    self.process_frame(
                        frame, recognizer, timestamp, time.monotonic(),
                        face_landmarker, pose_landmarker,
                    )
        except Exception as exc:  # Report anything to the UI instead of dying silently.
            if not self._stop.is_set():
                with self._lock:
                    self.camera_state = "error"
                self.add_log(str(exc), "error")
        finally:
            if capture is not None:
                capture.release()
            with self._lock:
                if self.camera_state != "error":
                    self.camera_state = "stopped"
                    self.add_log("Camera stopped.")
                self.gesture = None
                self.hand_count = 0
                self.diagnostic = ""
                self.controller.hold.reset()
                self.controller.wave.reset()
                rest = self.puppet.update(None, time.monotonic())  # avatar back to rest
                self._jpeg = placeholder_jpeg(
                    "Camera error" if self.camera_state == "error" else "Camera is off"
                )
                self._frame_seq += 1
            self._publish_avatar(rest)

    def process_frame(
        self, frame, recognizer, timestamp_ms: int, now: float,
        face_landmarker=None, pose_landmarker=None,
    ) -> None:
        """Recognize, update state, run actions and publish one preview frame."""
        frame = cv2.flip(frame, 1)  # Mirror view; MediaPipe handedness expects it.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = recognizer.recognize_for_video(image, timestamp_ms)
        face_points = shoulders = None
        if face_landmarker is not None and self.face_subscribers > 0:
            face_points, shoulders = self._track_face(
                face_landmarker, pose_landmarker, image, frame, timestamp_ms, now
            )
        hands = result.hand_landmarks or []
        primary = select_primary_hand(hands)
        observation = Observation()
        diagnostic = ""
        if primary is not None:
            wrist = hands[primary][0]
            handedness = result.handedness[primary] if primary < len(result.handedness) else []
            gesture, diagnostic = self._classify(result, primary)
            observation = Observation(
                gesture=gesture,
                position=(float(wrist.x), float(wrist.y)),
                hand_key=handedness[0].category_name if handedness else None,
            )

        with self._lock:
            outcomes = self.controller.observe(observation, now)
            self.gesture = observation.gesture
            self.hand_count = len(hands)
            self.diagnostic = diagnostic
        for outcome in outcomes:
            self._handle(outcome, now)

        draw_hands(frame, hands, primary)
        if face_points is not None:
            draw_face(frame, face_points, shoulders)
        with self._lock:
            fire, shake = self.fire_active, self.shake_started
        frame = draw_effects(frame, fire, shake, now)
        jpeg = encode_jpeg(frame)
        with self._lock:
            self._jpeg = jpeg
            self._frame_seq += 1

    def _track_face(self, face_landmarker, pose_landmarker, image, frame, timestamp_ms: int, now: float):
        """Track face (and shoulders) and move the avatar. Returns what was found."""
        height, width = frame.shape[:2]
        result = face_landmarker.detect_for_video(image, timestamp_ms)
        points = None
        if result.face_landmarks:
            points = np.array(
                [(p.x * width, p.y * height, p.z * width) for p in result.face_landmarks[0]],
                dtype=np.float64,
            )
        shoulders = None
        mesh = self.puppet.mesh
        if pose_landmarker is not None and mesh is not None and mesh.shoulders.size:
            pose = pose_landmarker.detect_for_video(image, timestamp_ms)
            shoulders = avatar.shoulders_from_pose(pose.pose_landmarks, width, height)
        with self._lock:
            positions = self.puppet.update(points, now, shoulders)
        self._publish_avatar(positions)
        return points, shoulders

    def _classify(self, result, index: int) -> tuple[str | None, str]:
        """Returns the gesture and a short note on what each recognizer saw."""
        rule_gesture = classify_gesture(result.hand_landmarks[index])
        rules_note = f"Finger rules see {_name(rule_gesture)}."
        if self.settings.recognizer == "landmarks":
            return rule_gesture, rules_note

        categories = result.gestures[index] if index < len(result.gestures) else []
        best = categories[0] if categories else None
        model_gesture = (
            gesture_from_category(best.category_name, best.score, self.settings.min_score)
            if best
            else None
        )
        if best is None:
            model_note = "Model sees nothing."
        else:
            seen = _name(RECOGNIZER_CATEGORIES.get(best.category_name))
            # Rounded to 5% so the readout doesn't flicker every frame.
            model_note = f"Model sees {seen} ({round(best.score * 20) * 5}%)."
        return combine_readings(model_gesture, rule_gesture), f"{model_note} {rules_note}"

    # ----- running actions --------------------------------------------------

    def _handle(self, outcome: Outcome, now: float) -> None:
        action = outcome.action
        if not outcome.run:
            if action.kind != NONE:
                self.add_log(outcome.message, "warn")
            return
        if action.kind == EFFECT:
            with self._lock:
                if action.effect == "fire_on":
                    self.fire_active = True
                elif action.effect == "fire_off":
                    self.fire_active = False
                elif action.effect == "shake":
                    self.shake_started = now
            self.add_log(outcome.message)
            return
        with self._lock:
            if self._running_action and not self._running_action.done():
                self.add_log(f"Skipped {action.label}: the last action is still running.", "warn")
                return
            self._running_action = self._executor.submit(self._run_action, action)

    def _run_action(self, action: Action) -> None:
        try:
            message = action.run() if action.run else action.label
            self.add_log(message, "action")
        except Exception as exc:
            if action.kind == KEYS:
                self.set_armed(False)
                self.add_log(f"{action.label} failed, so actions were turned off: {exc}", "error")
            else:
                self.add_log(f"{action.label} failed: {exc}", "error")

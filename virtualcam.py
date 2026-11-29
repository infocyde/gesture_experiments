"""Sends the avatar to a virtual camera, so Zoom, Teams, Discord or OBS can
use it like a webcam.

Frames are drawn in Python (avatar_render.py), not copied from the window:
the window stops drawing while it's minimized or hidden behind the call.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from avatar_logic import AvatarMesh
from avatar_render import OUTPUT_SIZE, AvatarRenderer, load_renderer, placeholder
from cameras import OBS_CAMERA, OutputDevice


FPS = 30
STATES = ("off", "starting", "on", "error")

# (frame number, avatar version, mesh or None, vertex positions or None, keep background still)
AvatarState = tuple[int, int, AvatarMesh | None, np.ndarray | None, bool]


def friendly_error(device: OutputDevice, exc: Exception) -> str:
    """What went wrong opening a virtual camera, and what to do about it."""
    detail = str(exc).strip() or type(exc).__name__
    if device.name == OBS_CAMERA:
        return (
            f"Couldn't open {device.name} ({detail}). If OBS is running its own "
            "virtual camera, select Stop Virtual Camera in OBS, then try again."
        )
    return f"Couldn't open {device.name} ({detail})."


class VirtualCamera:
    """Owns the thread that draws the avatar and sends it to one virtual camera."""

    def __init__(
        self,
        avatar_state: Callable[[], AvatarState],
        avatar_dir: Path,
        log: Callable[[str, str], None],
        subscribe: Callable[[int], None],
        size: tuple[int, int] = OUTPUT_SIZE,
        fps: int = FPS,
    ) -> None:
        self.avatar_state = avatar_state
        self.avatar_dir = avatar_dir
        self.log = log
        self.subscribe = subscribe  # keeps face tracking on while sending
        self.size = size
        self.fps = fps
        self.state = "off"
        self.device: OutputDevice | None = None
        self.error = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self.state in ("starting", "on")

    def start(self, device: OutputDevice) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self.state, self.device, self.error = "starting", device, ""
            self._thread = threading.Thread(
                target=self._run, args=(device,), name="virtual-camera", daemon=True
            )
            self._thread.start()

    def stop(self, wait: float = 0.0) -> None:
        self._stop.set()
        thread = self._thread
        if wait and thread:
            thread.join(timeout=wait)

    def _run(self, device: OutputDevice) -> None:
        self.subscribe(1)
        try:
            import pyvirtualcam

            width, height = self.size
            with pyvirtualcam.Camera(
                width, height, self.fps,
                backend=device.backend, device=device.device,
                fmt=pyvirtualcam.PixelFormat.BGR,
            ) as camera:
                with self._lock:
                    self.state = "on"
                self.log(f"Sending the avatar to {device.name}.", "info")
                self._send_frames(camera)
        except Exception as exc:  # Shown in the panel instead of dying silently.
            with self._lock:
                self.state, self.error = "error", friendly_error(device, exc)
            self.log(self.error, "error")
        finally:
            self.subscribe(-1)
            with self._lock:
                stopped = self.state != "error"
                if stopped:
                    self.state = "off"
            if stopped:
                self.log(f"Stopped sending to {device.name}.", "info")

    def _send_frames(self, camera) -> None:
        renderer: AvatarRenderer | None = None
        renderer_version = None
        drawn = None  # what the last frame showed: redrawn only when it changes
        frame = placeholder("Eye Catcher is starting", self.size)
        while not self._stop.is_set():
            seq, version, mesh, positions, separate = self.avatar_state()
            if mesh is None:
                key = ("none",)
                if drawn != key:
                    frame = placeholder("Upload an avatar picture in Eye Catcher", self.size)
            else:
                if renderer_version != version:
                    renderer_version = version
                    try:
                        renderer = load_renderer(self.avatar_dir, mesh, self.size)
                    except Exception as exc:  # e.g. files mid-update; try the next version
                        renderer = None
                        self.log(f"The virtual camera couldn't load the avatar: {exc}", "warn")
                key = (version, seq, separate, renderer is None)
                if drawn != key:
                    if renderer is None:
                        frame = placeholder("The avatar couldn't be loaded", self.size)
                    else:
                        frame = renderer.render(positions, separate)
            drawn = key
            camera.send(frame)
            camera.sleep_until_next_frame()

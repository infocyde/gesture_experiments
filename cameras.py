"""Connected cameras by name, and the virtual cameras the avatar can be sent to."""

from __future__ import annotations

from dataclasses import dataclass

import cv2


OBS_CAMERA = "OBS Virtual Camera"
UNITY_CAMERA = "Unity Video Capture"  # Unity Capture names its devices this, " #2"...
MAX_NAME_LENGTH = 200


@dataclass(frozen=True)
class CameraDevice:
    index: int  # for cv2.VideoCapture(index, cv2.CAP_DSHOW)
    name: str


@dataclass(frozen=True)
class OutputDevice:
    """A virtual camera: something Eye Catcher sends frames to and video calls read."""

    name: str  # what video call apps list it as
    backend: str  # pyvirtualcam's backend name
    device: str | None  # pyvirtualcam's device argument


def list_cameras() -> list[CameraDevice]:
    """Video devices in DirectShow order (the order cv2.CAP_DSHOW numbers them).

    Empty if they can't be listed; the app then falls back to camera numbers.
    """
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        found = enumerate_cameras(cv2.CAP_DSHOW)
    except Exception:
        return []
    cameras = []
    for camera in found:
        name = str(camera.name or "").strip()[:MAX_NAME_LENGTH] or f"Camera {camera.index}"
        cameras.append(CameraDevice(int(camera.index), name))
    return cameras


def is_virtual(name: str) -> bool:
    return name == OBS_CAMERA or name.startswith(UNITY_CAMERA)


def output_devices(cameras: list[CameraDevice]) -> list[OutputDevice]:
    """The virtual cameras among the connected cameras, OBS's first."""
    outputs: dict[str, OutputDevice] = {}
    for camera in cameras:
        if camera.name == OBS_CAMERA:
            outputs[camera.name] = OutputDevice(camera.name, "obs", None)
        elif camera.name.startswith(UNITY_CAMERA):
            outputs[camera.name] = OutputDevice(camera.name, "unitycapture", camera.name)
    return sorted(outputs.values(), key=lambda output: output.name != OBS_CAMERA)


def camera_labels(cameras: list[CameraDevice]) -> list[tuple[int, str]]:
    """(index, label) per camera; identical models get "(2)", "(3)"... after the first."""
    seen: dict[str, int] = {}
    labels = []
    for camera in cameras:
        seen[camera.name] = seen.get(camera.name, 0) + 1
        count = seen[camera.name]
        labels.append((camera.index, camera.name if count == 1 else f"{camera.name} ({count})"))
    return labels


def find_camera(cameras: list[CameraDevice], index: int, name: str) -> int | None:
    """Where the saved camera is now, or None if it isn't connected.

    Cameras get renumbered when one is plugged in or out, so the name wins;
    the saved number only picks between cameras with the same name. Without
    a saved name, or a list to look in, the number is all there is.
    """
    if not name or not cameras:
        return index
    if any(camera.index == index and camera.name == name for camera in cameras):
        return index
    for camera in cameras:
        if camera.name == name:
            return camera.index
    return None

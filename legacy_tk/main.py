from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from PIL import Image, ImageTk

from gesture_logic import FUN_GESTURES, GESTURES, WaveDetector, classify_gesture


APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
MODEL_PATH = APP_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
GESTURE_HOLD_SECONDS = 0.6
TRIGGER_COOLDOWN_SECONDS = 1.0
NO_ACTION = "No action"
MACRO_ACTIONS = (
    NO_ACTION,
    "Space",
    "Ctrl+Shift+M",
    "Ctrl+Alt+P",
    "Ctrl+Shift+S",
    "Alt+Tab",
)
DEFAULT_MAPPINGS = {
    "Open palm": "Space",
    "Fist": NO_ACTION,
    "Peace sign": "Ctrl+Shift+M",
    "Point": "Ctrl+Alt+P",
    "Thumbs up": "Ctrl+Shift+S",
}
BROWSER_PROCESS_NAMES = {
    "arc.exe",
    "brave.exe",
    "chrome.exe",
    "chromium.exe",
    "firefox.exe",
    "floorp.exe",
    "iexplore.exe",
    "librewolf.exe",
    "microsoftedge.exe",
    "msedge.exe",
    "opera.exe",
    "opera_gx.exe",
    "vivaldi.exe",
    "waterfox.exe",
    "zen.exe",
}


def _download_model() -> None:
    if MODEL_PATH.exists():
        return

    temporary_path = MODEL_PATH.with_suffix(".download")
    request = urllib.request.Request(
        MODEL_URL, headers={"User-Agent": "EyeCatcher-GestureUtility/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            with temporary_path.open("wb") as model_file:
                while chunk := response.read(64 * 1024):
                    model_file.write(chunk)
        if temporary_path.stat().st_size < 100_000:
            raise OSError("The downloaded hand model is unexpectedly small.")
        os.replace(temporary_path, MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)


def _publish_latest(target: queue.Queue, item: tuple) -> None:
    try:
        target.put_nowait(item)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        target.put_nowait(item)


def _run_macro(action: str) -> None:
    if action == NO_ACTION:
        return
    if action == "Space":
        pyautogui.press("space")
        return
    keys = [key.strip().lower() for key in action.split("+")]
    pyautogui.hotkey(*keys)


def _open_default_browser() -> bool:
    return webbrowser.open("about:blank", new=2, autoraise=True)


def _kill_browser_processes() -> tuple[int, int, list[str]]:
    process_names = sorted(name[:-4] for name in BROWSER_PROCESS_NAMES)
    names_literal = ", ".join(f"'{name}'" for name in process_names)
    script = f"""
$ErrorActionPreference = 'Stop'
$names = @({names_literal})
$targets = @(Get-Process -Name $names -ErrorAction SilentlyContinue)
$killed = @()
$failed = @()
foreach ($process in $targets) {{
    try {{
        Stop-Process -Id $process.Id -Force -ErrorAction Stop
        $killed += $process.Id
    }}
    catch {{
        $failed += "$($process.Id): $($_.Exception.Message)"
    }}
}}
[PSCustomObject]@{{found = $targets.Count; killed = $killed; failed = $failed}} |
    ConvertTo-Json -Compress
"""
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"PowerShell exited with code {result.returncode}."
        raise RuntimeError(detail)
    try:
        report = json.loads(result.stdout)
        found = int(report["found"])
        killed = report["killed"]
        failed = report["failed"]
        if not isinstance(killed, list):
            killed = [killed]
        if not isinstance(failed, list):
            failed = [failed]
        return found, len(killed), [str(error) for error in failed]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("Could not read the browser process-close report.") from exc


def _draw_fun_effects(
    frame,
    fire_active: bool,
    shake_started: float,
    now: float,
):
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
            cv2.fillPoly(
                overlay,
                [
                    np.array(
                        [
                            (center_x - half_width, base_y),
                            (center_x - half_width // 2, base_y - flame_height // 2),
                            (tip_x, base_y - flame_height),
                            (center_x + half_width // 2, base_y - flame_height // 3),
                            (center_x + half_width, base_y),
                        ],
                        dtype=np.int32,
                    )
                ],
                (15, 75, 245),
            )
            cv2.ellipse(
                overlay,
                (center_x, base_y - max(4, flame_height // 4)),
                (max(4, half_width // 2), max(8, flame_height // 2)),
                0,
                180,
                360,
                (0, 155, 255),
                -1,
            )
            cv2.ellipse(
                overlay,
                (center_x, base_y - max(3, flame_height // 5)),
                (max(3, half_width // 4), max(6, flame_height // 3)),
                0,
                180,
                360,
                (0, 225, 255),
                -1,
            )
        frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        cv2.putText(
            frame,
            "FIRE!",
            (16, max(32, height // 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 120, 255),
            3,
            cv2.LINE_AA,
        )

    shake_elapsed = now - shake_started
    shake_duration = 0.9
    if 0 <= shake_elapsed < shake_duration:
        strength = 12 * (1 - shake_elapsed / shake_duration)
        offset_x = int(math.sin(shake_elapsed * 2 * math.pi * 9) * strength)
        transform = np.float32([[1, 0, offset_x], [0, 1, 0]])
        frame = cv2.warpAffine(
            frame,
            transform,
            (width, height),
            borderMode=cv2.BORDER_REFLECT,
        )
        cv2.putText(
            frame,
            "SHAKE!",
            (max(8, width - 150), max(32, height // 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 220, 80),
            2,
            cv2.LINE_AA,
        )
    return frame


class GestureUtility:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Eye Catcher - Gesture Macros")
        self.root.minsize(720, 680)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        self.stop_event = threading.Event()
        self.frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self.event_queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.candidate_gesture: str | None = None
        self.candidate_since = 0.0
        self.gesture_fired = False
        self.last_trigger = 0.0
        self.wave_detector = WaveDetector()
        self.fun_candidate: str | None = None
        self.fun_candidate_since = 0.0
        self.fun_gesture_fired = False
        self.fire_active = False
        self.shake_started = float("-inf")

        self.status_var = tk.StringVar(value="Choose a camera and start.")
        self.gesture_var = tk.StringVar(value="Waiting for camera")
        self.camera_var = tk.StringVar(value="0")
        self.armed_var = tk.BooleanVar(value=False)
        self.fun_mode_var = tk.BooleanVar(value=True)
        self.mapping_vars = {
            gesture: tk.StringVar(value=DEFAULT_MAPPINGS[gesture])
            for gesture in GESTURES.values()
        }

        self._build_ui()
        self._load_config()
        self.root.after(25, self._poll)

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)

        ttk.Label(
            container,
            text="Show a hand to the camera. Hold a gesture briefly to activate its macro.",
            wraplength=680,
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        camera_row = ttk.Frame(container)
        camera_row.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(camera_row, text="Camera index:").pack(side="left")
        ttk.Entry(camera_row, textvariable=self.camera_var, width=5).pack(
            side="left", padx=(6, 12)
        )
        self.start_button = ttk.Button(
            camera_row, text="Start camera", command=self._start_camera
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            camera_row, text="Stop", command=self._stop_camera, state="disabled"
        )
        self.stop_button.pack(side="left", padx=6)

        self.preview = ttk.Label(
            container,
            text="Camera preview appears here",
            anchor="center",
            relief="sunken",
        )
        self.preview.grid(row=2, column=0, sticky="nsew")
        container.rowconfigure(2, weight=1)

        ttk.Label(
            container, textvariable=self.gesture_var, font=("Segoe UI", 13, "bold")
        ).grid(row=3, column=0, sticky="w", pady=(10, 4))

        mapping_frame = ttk.LabelFrame(container, text="Gesture-to-macro mappings", padding=10)
        mapping_frame.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        mapping_frame.columnconfigure(1, weight=1)
        ttk.Label(mapping_frame, text="Gesture").grid(row=0, column=0, sticky="w")
        ttk.Label(mapping_frame, text="Action").grid(row=0, column=1, sticky="w")
        for row, gesture in enumerate(GESTURES.values(), start=1):
            ttk.Label(mapping_frame, text=gesture).grid(
                row=row, column=0, sticky="w", padx=(0, 16), pady=3
            )
            ttk.Combobox(
                mapping_frame,
                textvariable=self.mapping_vars[gesture],
                values=MACRO_ACTIONS,
                state="readonly",
            ).grid(row=row, column=1, sticky="ew", pady=3)

        controls = ttk.Frame(container)
        controls.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        ttk.Checkbutton(
            controls,
            text="Fun mode (effects and browser gestures)",
            variable=self.fun_mode_var,
            command=self._toggle_fun_mode,
        ).pack(side="left")
        ttk.Checkbutton(
            controls,
            text="Enable macro triggers",
            variable=self.armed_var,
        ).pack(side="left")
        ttk.Button(controls, text="Save settings", command=self._save_config).pack(
            side="right"
        )
        ttk.Label(container, textvariable=self.status_var, wraplength=680).grid(
            row=6, column=0, sticky="w", pady=(8, 0)
        )

    def _load_config(self) -> None:
        if not CONFIG_PATH.exists():
            return
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("settings must be a JSON object")
            camera_index = config.get("camera_index", 0)
            mappings = config.get("mappings", {})
            if not isinstance(camera_index, int) or camera_index < 0:
                raise ValueError("camera_index must be a non-negative integer")
            if not isinstance(mappings, dict):
                raise ValueError("mappings must be an object")
            self.camera_var.set(str(camera_index))
            for gesture, action in mappings.items():
                if gesture in self.mapping_vars and action in MACRO_ACTIONS:
                    self.mapping_vars[gesture].set(action)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            messagebox.showwarning(
                "Settings not loaded",
                f"Could not read {CONFIG_PATH.name}: {exc}\nUsing built-in defaults.",
            )

    def _save_config(self) -> None:
        try:
            camera_index = int(self.camera_var.get())
            if camera_index < 0:
                raise ValueError("Camera index must be zero or greater.")
            config = {
                "camera_index": camera_index,
                "mappings": {
                    gesture: variable.get()
                    for gesture, variable in self.mapping_vars.items()
                },
            }
            CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
            self.status_var.set(f"Settings saved to {CONFIG_PATH.name}.")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save settings", str(exc))

    def _start_camera(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            camera_index = int(self.camera_var.get())
            if camera_index < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid camera", "Enter a camera index of 0 or greater.")
            return

        self.stop_event.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_var.set("Starting camera and hand detector...")
        self.worker = threading.Thread(
            target=self._camera_worker, args=(camera_index,), daemon=True
        )
        self.worker.start()

    def _stop_camera(self) -> None:
        self.stop_event.set()
        self.status_var.set("Stopping camera...")
        self.stop_button.configure(state="disabled")

    def _camera_worker(self, camera_index: int) -> None:
        capture = None
        try:
            _download_model()
            capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(camera_index)
            if not capture.isOpened():
                raise RuntimeError(
                    f"Could not open camera {camera_index}. Check the camera index and permissions."
                )

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
                self.event_queue.put(("started", None))
                last_timestamp = 0
                while not self.stop_event.is_set():
                    success, frame = capture.read()
                    if not success:
                        raise RuntimeError("The camera stopped returning frames.")

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
                    last_timestamp = timestamp
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                        timestamp,
                    )

                    gesture = None
                    wave_detected = False
                    if result.hand_landmarks:
                        for hand in result.hand_landmarks:
                            gesture = classify_gesture(hand)
                            wave_detected = self.wave_detector.update(
                                float(hand[0].x), time.monotonic()
                            )
                            for landmark in hand:
                                center = (
                                    int(landmark.x * frame.shape[1]),
                                    int(landmark.y * frame.shape[0]),
                                )
                                cv2.circle(frame, center, 3, (70, 220, 100), -1)
                            if gesture:
                                break
                    else:
                        self.wave_detector.reset()

                    if gesture:
                        cv2.putText(
                            frame,
                            GESTURES.get(gesture) or FUN_GESTURES.get(gesture, gesture),
                            (16, 36),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (70, 220, 100),
                            2,
                        )
                    _publish_latest(
                        self.frame_queue, (frame, gesture, wave_detected)
                    )
        except Exception as exc:
            if not self.stop_event.is_set():
                self.event_queue.put(("error", str(exc)))
        finally:
            if capture is not None:
                capture.release()
            self.event_queue.put(("stopped", None))

    def _poll(self) -> None:
        while True:
            try:
                event, detail = self.event_queue.get_nowait()
            except queue.Empty:
                break
            if event == "started":
                self.status_var.set("Camera is running. Macros are disabled until enabled.")
            elif event == "error":
                self.status_var.set(f"Camera error: {detail}")
                messagebox.showerror("Camera or model error", detail)
            elif event == "stopped":
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")

        try:
            frame, gesture, wave_detected = self.frame_queue.get_nowait()
        except queue.Empty:
            pass
        else:
            now = time.monotonic()
            self._update_gesture(gesture)
            self._update_fun_mode(gesture, wave_detected, now)
            frame = _draw_fun_effects(
                frame,
                self.fire_active,
                self.shake_started,
                now,
            )
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((720, 430))
            self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo, text="")

        self.root.after(25, self._poll)

    def _toggle_fun_mode(self) -> None:
        if not self.fun_mode_var.get():
            self.fire_active = False
            self.shake_started = float("-inf")
            self.fun_candidate = None
            self.fun_gesture_fired = False
            self.status_var.set("Fun mode is off.")
        else:
            self.status_var.set(
                "Fun mode: fist/fire, flat palm/extinguish, wave/shake, "
                "thumbs-up/open browser, thumbs-down/kill browsers."
            )

    def _update_fun_mode(
        self, gesture: str | None, wave_detected: bool, now: float
    ) -> None:
        if not self.fun_mode_var.get():
            return

        if wave_detected:
            self.shake_started = now

        if gesture != self.fun_candidate:
            self.fun_candidate = gesture
            self.fun_candidate_since = now
            self.fun_gesture_fired = False
        if (
            gesture not in ("fist", "open_palm", "thumbs_up", "thumbs_down")
            or self.fun_gesture_fired
            or now - self.fun_candidate_since < GESTURE_HOLD_SECONDS
        ):
            return

        self.fun_gesture_fired = True
        if gesture == "thumbs_up":
            try:
                if _open_default_browser():
                    self.status_var.set("Fun mode: opened a blank browser tab.")
                else:
                    self.status_var.set("Fun mode: could not open a browser.")
            except (OSError, webbrowser.Error) as exc:
                self.status_var.set(f"Fun mode: could not open a browser: {exc}")
        elif gesture == "thumbs_down":
            try:
                found, killed, failed = _kill_browser_processes()
                if failed:
                    self.status_var.set(
                        f"Fun mode: killed {killed} of {found} browser process(es); "
                        f"failed: {'; '.join(failed)}"
                    )
                elif killed:
                    self.status_var.set(
                        f"Fun mode: killed {killed} browser process(es)."
                    )
                else:
                    self.status_var.set("Fun mode: no browser processes found.")
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.status_var.set(f"Fun mode: could not kill browsers: {exc}")
        elif gesture == "fist":
            self.fire_active = True
            self.status_var.set("Fun mode: fire started! Show a flat palm to put it out.")
        else:
            self.fire_active = False
            self.status_var.set("Fun mode: fire extinguished.")

    def _update_gesture(self, gesture: str | None) -> None:
        now = time.monotonic()
        if gesture != self.candidate_gesture:
            self.candidate_gesture = gesture
            self.candidate_since = now
            self.gesture_fired = False

        if gesture is None:
            self.gesture_var.set("No gesture detected")
            return

        label = GESTURES.get(gesture, FUN_GESTURES.get(gesture))
        if label is None:
            self.gesture_var.set("Unknown gesture")
            return
        self.gesture_var.set(f"Detected: {label}")
        if gesture not in GESTURES:
            return
        if now - self.candidate_since < GESTURE_HOLD_SECONDS:
            self.status_var.set(f"Hold {label} steady to confirm.")
            return
        if self.gesture_fired:
            return
        self.gesture_fired = True

        action = self.mapping_vars[label].get()
        if not self.armed_var.get():
            self.status_var.set(
                f"{label} recognized. Enable macros, then release and hold a gesture again."
            )
            return
        if action == NO_ACTION:
            self.status_var.set(f"{label} has no action assigned.")
            return
        if now - self.last_trigger < TRIGGER_COOLDOWN_SECONDS:
            self.status_var.set("Macro cooldown active. Release and try again shortly.")
            return
        try:
            _run_macro(action)
            self.last_trigger = now
            self.status_var.set(f"Ran {action} for {label}.")
        except Exception as exc:
            self.armed_var.set(False)
            self.status_var.set(f"Macro failed; triggers disabled: {exc}")

    def _close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    GestureUtility(root)
    root.mainloop()


if __name__ == "__main__":
    main()

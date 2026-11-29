# Eye Catcher - Gesture Macros

A small Windows desktop utility that uses a webcam to recognize a few hand poses and optionally send keyboard shortcuts to the currently focused application.

## Run

Use Python 3.10 through 3.13. If you need a virtual environment, create one from this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The hand-landmark model is downloaded from Google's MediaPipe model storage the first time you start the camera. Camera frames are processed locally and are not uploaded.

## Use

1. Choose a camera index (usually `0`) and start the camera.
2. Set an action for each gesture and select **Save settings** to persist the camera and mappings.
3. Select **Enable macro triggers** only when ready. Triggers are disabled by default.
4. Hold a gesture steadily for about 0.6 seconds. Each hold triggers at most once; release the gesture before triggering it again.
5. **Fun mode** is enabled by default: hold a fist to start animated flames, show a flat/open palm to extinguish them, wave side to side to shake the preview, hold thumbs-up to open a blank tab in the default browser, or thumbs-down to force-kill recognized browser processes.

Supported poses are open palm, fist, peace sign, pointing, and thumbs-up. Recognition is a lightweight pose heuristic and works best when the hand is roughly upright and visible. Available actions are fixed keyboard keys/chords; arbitrary commands are not executed. Keyboard actions go to whichever application is focused.
Fire and shake effects are preview-only. The browser actions use Python's built-in `webbrowser` module and PowerShell; no browser plugin is required. Thumbs-down force-kills recognized browser processes without confirmation, which can discard unsaved work or interrupt downloads. Disable **Fun mode** to turn these actions off; keyboard macro triggers remain controlled separately.

## Test gesture recognition

```powershell
python -m unittest discover -s tests
```

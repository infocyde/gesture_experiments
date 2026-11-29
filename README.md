# Eye Catcher

A Windows app that watches your webcam and does two things:

- **Gestures:** turns hand gestures into actions, such as preview effects,
  keyboard shortcuts, or opening and closing browsers.
- **Avatar:** animates a face picture you upload so it follows your face:
  expressions, mouth and head movement.

The interface is a local [FastHTML](https://fastht.ml) page shown in its own
window. Camera frames and pictures are processed on your computer and never
uploaded.

## Run

You need [uv](https://docs.astral.sh/uv/) and Windows. uv installs a suitable
Python (3.11 to 3.13) if you don't have one.

```powershell
uv sync
uv run main.py
```

The first time you start the camera, the app downloads MediaPipe's gesture model
(about 8 MB) and face model (about 4 MB) from Google, and checks their SHA-256
hashes before using them. The first avatar upload also downloads a background
separation model (about 16 MB).

Options:

| Command | What it does |
| --- | --- |
| `uv run main.py` | Opens Eye Catcher in its own window (recommended). |
| `uv run main.py --browser` | Opens it in your default browser instead. |
| `uv run main.py --browser --no-open` | Prints the link without opening anything. |
| `uv run main.py --port 8765` | Uses a fixed port instead of any free one. |
| `uv run main.py --data-dir D:	est` | Keeps `config.json` and `avatars/` in another folder, for trying things without touching your own. |
| `uv run main.py --video clip.mp4` | For testing: plays a video file (looped) instead of the camera. Record one with the Windows Camera app. |

## Use

1. Choose your camera from the list and select **Start camera**. Plugged one in
   after starting Eye Catcher? Select **Refresh list**. The choice is saved by
   name, so it's found again even if Windows renumbers your cameras.
2. Choose an action for each gesture. Changes are saved to `config.json` right away.
3. Select **Turn on actions** when you're ready. Actions are always off when the app starts.
4. Hold a gesture still for 0.6 seconds to trigger it once. Lower your hand before
   repeating it. Waving needs three side-to-side swings.

Gestures: open palm, fist, peace sign, point, thumbs up, thumbs down, "I love you"
and wave. Under the gesture name, the app shows what the model and the finger
rules each see, which helps when a gesture isn't being picked up.

Default actions:

| Gesture | Action |
| --- | --- |
| Fist | Start fire effect |
| Open palm | Put out fire |
| Wave | Shake preview |
| Thumbs up | Open a blank browser tab (needs actions on) |
| Thumbs down | Close all browser windows (needs actions on, hold 1.5 s) |
| Peace sign | Press Ctrl+Shift+M (needs actions on) |
| Point | Press Ctrl+Alt+P (needs actions on) |

| Action type | Needs actions turned on | Notes |
| --- | --- | --- |
| Preview effects (fire, put out fire, shake) | No | Only change the preview. |
| Keyboard (Space, Ctrl+Shift+M, ...) | Yes | Keys go to whichever app is focused. |
| Open a blank browser tab | Yes | Uses your default browser. |
| Close all browser windows | Yes | Hold 1.5 s. Like clicking each window's X button, so browsers can still ask before closing. |
| Force-kill all browsers | Yes | Hold 1.5 s. Ends browser processes immediately; unsaved work is lost. |

Each gesture runs exactly one action. Waves can't trigger the two browser-closing
actions, because a wave has no hold time to protect against accidents. If a
keyboard action fails, actions turn themselves off.

If you run with `--browser`, closing or force-killing browsers also closes the
Eye Catcher page. The app's own window uses WebView2, which isn't affected.

## Avatar

1. Open the **Avatar** tab and upload a picture with one clear, front-facing face
   (PNG, JPEG or WebP, up to 15 MB). It's saved in `avatars/` and reloaded next time.
2. Start the camera and look at it with a relaxed face for a second. That's your
   neutral pose; the avatar copies how your face moves away from it.
3. Adjust **Expression strength** and **Head movement**. **Recalibrate neutral
   face** if you weren't relaxed during step 2. **Show the mesh** draws the
   triangles the picture is warped with.
4. **Keep the background still** (on by default) moves only the person. Turn it
   off if the cut-out around the person looks wrong for a picture.

Face tracking only runs while the Avatar tab is open. The avatar's frame takes
the picture's shape; any space left over (around very tall pictures, say) shows
a blurred copy of the picture's background.

How it works: the face model finds the same 478 points on your face and on the
picture. Each frame, your head pose and your expression are separated, the
expression is rescaled to the avatar's proportions, and the picture is warped
triangle by triangle in the browser (WebGL). When the avatar's mouth is closed
in the picture, a dark mouth is drawn behind the lips for when it opens.

Background separation: at upload, MediaPipe's selfie segmenter finds the person
(hair, skin, clothes). The picture is split into the person, which is warped,
and a background plate, which never moves. Where the person was, the plate is a
soft blend of the surrounding colours, so moving the head reveals a smooth
guess rather than a hole.

### Virtual camera: the avatar in Zoom, Teams, Discord or OBS

1. Install [OBS Studio](https://obsproject.com) (free). It comes with a virtual
   camera called **OBS Virtual Camera**. You don't need to open OBS.
2. In the Avatar tab's **Virtual camera** panel, select **Start sending**.
3. In your call app, choose **OBS Virtual Camera** as the camera.

It sends 1280×720 at 30 frames a second. Pictures with another shape get the
same blurred backdrop at the sides as in the window. While it's sending, face
tracking keeps running even with the Avatar tab closed, and it keeps working
while the Eye Catcher window is minimized or behind the call: the frames are
drawn in Python (`avatar_render.py`), not copied from the window. The mesh
overlay ("Show the mesh") isn't sent.

- If OBS is open and running its own virtual camera, Eye Catcher can't use it.
  Select **Stop Virtual Camera** in OBS first.
- Eye Catcher won't read from the camera it's sending to (a feedback loop), so
  keep your real webcam selected on the Gestures tab.
- Call apps usually mirror your own preview. Other people see the avatar the
  right way round.
- If you have other virtual cameras (for example Unity Capture), they're listed
  in **Send to** as well.

Limits: it can only stretch what's in the picture, so there are no teeth or
closed eyes, and turning your head more than about 25° looks flat. The filled-in
background is a blur, not real detail, so big head moves show a soft patch. Drawn and
animal avatars usually aren't detected yet. [TODO.md](TODO.md) has the plan for
the point editor (phase 2) and extras such as blinks and an optional AI engine
(phase 3).

## Recognition

- **MediaPipe model, finger rules as backup** (default): MediaPipe's trained
  gesture recognizer handles tilted hands and gives a confidence score; readings
  below `min_score` (0.5 in `config.json`) count as unsure. When the model is
  unsure, the finger rules can still report an open palm, because "all four
  fingers pointing up" is hard to produce by accident. They don't fill in other
  gestures; for example, they read a sideways thumbs-down as a peace sign.
- **Finger rules only**: a simple rule set based on finger positions. It only
  works with an upright hand and can't detect "I love you". It's kept as a
  starting point for custom gestures.

Misreads shorter than 0.3 seconds don't restart a hold.

With two hands in view, the one closest to the camera is tracked.

## Security

The interface is a web server, so it's locked down to this computer:

- It listens on `127.0.0.1` only, on a random port.
- Each launch creates a random token. The window opens with it and gets a
  `SameSite=Strict`, HTTP-only cookie; requests without it are refused.
- Requests whose `Host` header isn't `127.0.0.1` or `localhost` are refused,
  which blocks DNS-rebinding attacks.
- Changes (POST requests) must come from the app's own origin, so other
  websites can't turn on actions or change mappings.
- These checks run before a request is read, so a refused upload is never
  stored, even temporarily.
- Uploaded pictures must decode as images, are resized to at most 1024 pixels,
  and are saved under a fixed name the app chooses.
- htmx is served from `static/vendor/`, not a CDN.

## Project layout

| File | What it holds |
| --- | --- |
| `main.py` | Starts the engine, the local server and the window. |
| `webapp.py` | FastHTML routes, page layout, tabs, live updates (SSE) and the video stream (MJPEG). |
| `avatar_ui.py` | The Avatar tab: its page section, status and routes. |
| `engine.py` | Camera and MediaPipe thread (gestures and face); runs actions on a background worker. |
| `avatar_logic.py` | Pure avatar math: mesh building, calibration, head pose and expression transfer. |
| `avatar.py` | Avatar pictures: upload checks, finding the face, saving and loading. |
| `avatar_render.py` | Draws the avatar mesh in Python (NumPy and OpenCV), for the virtual camera. |
| `virtualcam.py` | The thread that sends the avatar to a virtual camera (`pyvirtualcam`). |
| `cameras.py` | Lists cameras by name and finds the virtual cameras among them. |
| `face_topology.py` | The face mesh's triangles and outlines (generated by `tools/gen_face_topology.py`). |
| `controller.py` | Turns per-frame observations into actions: hold timing, arming, cooldown. |
| `gesture_logic.py` | Pure gesture logic: classifiers, hold trigger, wave detector. |
| `actions.py` | The list of everything a gesture can trigger. |
| `browsers.py` | Opening, closing and force-killing browsers. |
| `effects.py` | Drawing hand points, the face outline and effects on the preview. |
| `config.py` | Loading, validating and saving `config.json`. |
| `static/` | CSS, the live-update and tab script, the avatar renderer (`avatar.js`) and the bundled htmx. |

To add an action, add an `Action` to `ACTIONS` in `actions.py`. It appears in the
gesture menus automatically. Mark it `destructive=True` if it can lose work; that
gives it the 1.5-second hold and keeps it away from waves.

## Tests

```powershell
uv run python -m unittest discover -s tests
```

The tests don't need a camera or display.

## Previous version

The original Tkinter version is in `legacy_tk/` for reference. It isn't used by
the app and can be deleted.

# Avatar roadmap

Phase 1 is done: human-like avatars with automatic face points, neutral-face
calibration, expressions and head movement, a dark mouth behind the lips, a
still background behind the person, and a WebGL renderer in the Avatar tab.
Phases 2 and 3 are next.

## Phase 2: point editor (cartoon, animal and anime avatars)

The face detector usually finds no face in drawn or non-human pictures, and
sometimes places points slightly off on real ones.

- [ ] When detection fails (or on request), lay the 478-point face template over
      the picture so it can be moved, scaled and rotated as a whole.
- [ ] About 15 draggable handles: eye corners, upper and lower eyelids, brows,
      mouth corners, upper and lower lip, nose tip, chin, jaw sides.
- [ ] The other points follow the handles smoothly (thin-plate spline from the
      handles' moves). Pure function in `avatar_logic.py`, with tests.
- [ ] Save handle positions next to the picture (`avatars/avatar.json`), so the
      editor reopens where you left off.
- [ ] Use the same editor to fine-tune automatic results.
- [ ] Per-region strength (eyes, brows, mouth) for stylized faces whose features
      are far bigger or smaller than a real face's. `REGION_SCALE_LIMITS` in
      `avatar_logic.py` caps today's automatic version.
- [ ] Upload error for "no face found" links straight to the editor.

## Phase 3: extras

### Better-looking motion
- [ ] Blinks drawn as eyelids: paint skin sampled from above the eye over it,
      driven by the face model's `eyeBlinkLeft/Right` scores (turn on
      `output_face_blendshapes`), instead of squeezing the eye texture.
- [ ] Teeth: a simple upper-teeth shape behind the upper lip when the mouth
      opens, in front of the dark mouth.
- [ ] Pin the body: today, long background triangles run from the head ring to
      the picture border, so big head moves make the torso sway slightly. Add
      fixed anchor points along the shoulders and neck base.
- [ ] Better background fill: today's "push-pull" blur leaves a soft patch where
      the head moves away. A GPU inpainting model (for example LaMa) could
      invent real-looking background detail at upload time.
- [ ] Background separation for drawn avatars: the selfie segmenter is trained
      on photos; phase 2's editor could let you paint the person mask instead.
- [ ] Framing option: "whole picture" or "head and shoulders" (zoom the WebGL
      view on the face).

### Gestures and the avatar
- [ ] Gesture actions that affect the avatar (fire on the avatar, a wink, a
      preset expression), added to `ACTIONS` in `actions.py`.

### Use it outside the app
- [x] Virtual webcam for Zoom, Teams, Discord: frames drawn in Python
      (`avatar_render.py`, a piecewise-affine warp with one cv2.remap) and sent
      with `pyvirtualcam` to OBS Virtual Camera. Avatar tab, "Virtual camera".
- [ ] Virtual webcam extras: fire and shake effects on the avatar, a choice of
      output size, and "head and shoulders" framing.

### AI engine (RTX 4070 laptop, 8 GB)
- [ ] Optional LivePortrait engine behind the same tab: it generates teeth,
      closed eyes and turned heads that mesh warping can't. Needs PyTorch with
      CUDA; check real-time speed on the 4070 laptop GPU before committing to it.
- [ ] Check licenses before shipping: LivePortrait's code is MIT, but some of
      the face models it uses (InsightFace) are for non-commercial research only.
- [ ] Keep the mesh engine as the default and fallback (no GPU, no big download).
- [ ] Engine choice in the Avatar tab; the browser shows MJPEG frames from the
      AI engine instead of drawing the mesh.

## Known limits of the mesh engine (phase 1)
- Turning the head more than about 25° looks like a paper cut-out.
- Only what's in the picture can be shown: no teeth, no closed eyes, no side of
  the head.
- Glasses in the avatar picture bend with the face.

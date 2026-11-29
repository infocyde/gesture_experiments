"""The Avatar tab: page section, live status fragment and routes."""

from __future__ import annotations

import asyncio
import json

from fasthtml.common import (
    H2, Button, Canvas, Div, Form, Img, Input, Label, Main, Option, P, RedirectResponse,
    Response, Section, Select, Small, Span, StreamingResponse,
)
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse

from avatar import MAX_UPLOAD_BYTES
from avatar_render import OUTPUT_SIZE
from virtualcam import FPS
from config import AVATAR_EXPRESSION_RANGE, AVATAR_HEAD_RANGE


STREAM_INTERVAL = 1 / 60
NO_STORE = {"Cache-Control": "no-store"}
STATUS_TEXT = {
    "no_face": ("No face in view", "Face the camera so the avatar can follow you."),
    "calibrating": ("Hold a relaxed face", "Look straight at the camera for a second."),
    "tracking": ("Following your face", "If the avatar's resting face looks off, recalibrate."),
}


def _corners():
    return (
        Span(cls="corner tl"), Span(cls="corner tr"),
        Span(cls="corner bl"), Span(cls="corner br"),
    )


def avatar_status(snap: dict):
    """Live status under the avatar; re-sent over SSE when it changes."""
    state = snap["avatar"]
    camera = snap["camera_state"]
    action = None
    if state["status"] == "no_avatar":
        title, detail = "Upload a face picture", "Choose a picture on the right to use as your avatar."
    elif camera == "error":
        title = "Camera didn't start"
        detail = "The Activity list on the Gestures tab says what went wrong."
    elif camera != "running":
        title = "Starting the camera" if camera == "starting" else "Start the camera"
        detail = "The avatar follows your face once the camera is on."
        action = Button(
            "Start camera",
            hx_post="/camera/start",
            hx_vals=json.dumps({"camera_index": str(snap["camera_index"])}),
            id="avatar-camera-button",
            disabled=camera == "starting",
        )
    else:
        title, detail = STATUS_TEXT[state["status"]]

    notice = state["notice"]
    calibrating = camera == "running" and state["status"] == "calibrating"
    percent = int(state["calibration"] * 100)
    return Div(
        H2(title, cls="readout-title"),
        P(detail, cls="readout-detail"),
        P(notice[0], cls="error" if notice[1] == "error" else "notice") if notice else None,
        Div(
            Div(cls="hold-fill", style=f"width:{percent}%"),
            cls="hold-bar",
            role="progressbar",
            aria_label="Calibration progress",
            aria_valuemin="0",
            aria_valuemax="100",
            aria_valuenow=str(percent),
        )
        if calibrating
        else None,
        action,
        id="avatar-status",
        cls="readout",
        aria_live="polite",
    )


def virtual_camera_panel(snap: dict):
    """Sends the avatar to a virtual camera; re-sent over SSE when it changes."""
    output = snap["virtual_camera"]
    state, device, devices = output["state"], output["device"], output["devices"]
    busy = state in ("starting", "on")
    width, height = OUTPUT_SIZE
    if state == "starting":
        status = f"Opening {device}..."
    elif state == "on" and snap["avatar"]["status"] == "no_avatar":
        status = "Sending a placeholder until you upload a picture."
    elif state == "on" and snap["camera_state"] != "running":
        status = "Sending the avatar, standing still. Start the camera so it follows your face."
    elif state == "on":
        status = f"Sending the avatar to {device} ({width}×{height}, {FPS} fps)."
    elif state == "error":
        status = output["error"]
    else:
        status = "Not sending."

    if devices:
        picker = (
            Label("Send to", fr="virtual-camera-device"),
            Div(
                Select(
                    *[Option(name, value=name, selected=name == device) for name in devices],
                    id="virtual-camera-device",
                    name="device",
                    disabled=busy,
                    hx_post="/virtual-camera/select",
                    hx_trigger="change",
                ),
                Button("Stop sending", type="submit", id="virtual-camera-button", cls="secondary")
                if busy
                else Button("Start sending", type="submit", id="virtual-camera-button"),
                cls="camera-row",
            ),
        )
    else:
        picker = (
            P(
                "No virtual camera found. Install OBS Studio, which includes one, "
                "then select Refresh list.",
                cls="notice",
            ),
        )
    return Form(
        H2("Virtual camera"),
        P(
            "Use the avatar as your webcam in Zoom, Teams, Discord or OBS: start sending, "
            "then choose this camera in that app. It keeps working while this window is "
            "minimized.",
            cls="help",
        ),
        *picker,
        Div(
            Small(
                status,
                cls="camera-state " + {"on": "state-running", "error": "state-error"}.get(state, ""),
                role="status",
            ),
            Button(
                "Refresh list",
                type="button",
                id="virtual-camera-refresh",
                hx_post="/cameras/refresh",
                cls="secondary small",
                title="Look again for virtual cameras",
            ),
            cls="camera-foot",
        ),
        id="virtual-camera",
        hx_post="/virtual-camera/stop" if busy else "/virtual-camera/start",
        cls="panel",
    )


def _slider(element_id: str, name: str, label: str, value: float, bounds: tuple[float, float]):
    return Div(
        Label(label, fr=element_id),
        Div(
            Input(
                type="range",
                id=element_id,
                name=name,
                min=f"{bounds[0]:g}",
                max=f"{bounds[1]:g}",
                step="0.1",
                value=f"{value:g}",
            ),
            Span(f"{value:.1f}×", cls="slider-value", data_for=element_id, aria_hidden="true"),
            cls="slider-row",
        ),
        cls="slider",
    )


def avatar_tab(snap: dict):
    state = snap["avatar"]
    return Main(
        Div(
            Section(
                Div(
                    Canvas(id="avatar-canvas", role="img", aria_label="Your avatar, following your face"),
                    P("No avatar yet. Upload a face picture to start.", id="avatar-empty", cls="avatar-empty"),
                    *_corners(),
                    cls="viewfinder avatar-stage",
                ),
                avatar_status(snap),
                cls="stage",
            ),
            cls="primary",
        ),
        Section(
            Div(
                H2("Your camera"),
                Img(data_src="/video", alt="Live camera preview with your face outline", cls="mini-preview"),
                P("Your face outline is drawn on the preview while this tab is open.", cls="help"),
                cls="panel",
            ),
            virtual_camera_panel(snap),
            Form(
                H2("Avatar picture"),
                P(
                    "Use a picture with one clear, front-facing face. PNG, JPEG or WebP, up to 15 MB.",
                    cls="help",
                ),
                Label("Picture", fr="avatar-file"),
                Div(
                    Input(
                        type="file",
                        id="avatar-file",
                        name="picture",
                        accept="image/png,image/jpeg,image/webp",
                        required=True,
                    ),
                    Button("Upload picture", type="submit"),
                    cls="upload-row",
                ),
                method="post",
                action="/avatar/upload",
                enctype="multipart/form-data",
                cls="panel",
            ),
            Div(
                H2("Movement"),
                Form(
                    _slider("avatar-expression", "expression", "Expression strength",
                            state["expression"], AVATAR_EXPRESSION_RANGE),
                    _slider("avatar-head", "head", "Head movement", state["head"], AVATAR_HEAD_RANGE),
                    Div(
                        Input(
                            type="checkbox",
                            id="avatar-separate",
                            name="separate",
                            value="1",
                            checked=state["separate"],
                        ),
                        Label("Keep the background still", fr="avatar-separate"),
                        cls="check",
                    ),
                    P(
                        "Only the person moves; the background behind them is filled in. "
                        "Turn this off if the cut-out around the person looks wrong.",
                        cls="help check-help",
                    ),
                    hx_post="/avatar/settings",
                    hx_trigger="change",
                ),
                Div(
                    Input(type="checkbox", id="avatar-wireframe"),
                    Label("Show the mesh", fr="avatar-wireframe"),
                    cls="check",
                ),
                cls="panel",
            ),
            Div(
                H2("Calibration"),
                P(
                    "The avatar copies how your face moves away from its relaxed pose. "
                    "Recalibrate if you weren't relaxed when it was captured.",
                    cls="help",
                ),
                Button("Recalibrate neutral face", hx_post="/avatar/recalibrate", cls="secondary"),
                cls="panel",
            ),
            cls="controls",
            aria_label="Avatar settings",
        ),
        id="tab-avatar",
        role="tabpanel",
        aria_labelledby="tab-button-avatar",
        hidden=True,
        cls="layout",
    )


def register_avatar_routes(rt, engine) -> None:
    @rt("/avatar/upload")
    async def post(picture: UploadFile | None = None):
        if picture is None or not hasattr(picture, "read"):
            engine.set_avatar_from_upload(b"")
        else:
            try:
                data = await picture.read(MAX_UPLOAD_BYTES + 1)
            finally:
                await picture.close()
            await asyncio.to_thread(engine.set_avatar_from_upload, data)
        return RedirectResponse("/#avatar", status_code=303)

    @rt("/avatar/image/{layer}")
    def get(layer: str):
        path = engine.avatar_layer_path(layer)  # None unless the name is on the list
        if path is None or not path.exists():
            return Response("No such avatar picture.", status_code=404)
        return FileResponse(path, media_type="image/png", headers=NO_STORE)

    @rt("/avatar/mesh")
    def get():
        return JSONResponse(engine.avatar_mesh_json(), headers=NO_STORE)

    @rt("/avatar/recalibrate")
    def post():
        engine.recalibrate_face()
        return Response(status_code=204)

    @rt("/avatar/settings")
    def post(expression: float = 1.0, head: float = 1.0, separate: str = ""):
        # An unticked checkbox isn't sent at all, so a missing value means "off".
        engine.set_avatar_settings(expression, head, separate == "1")
        return Response(status_code=204)

    @rt("/virtual-camera/start")
    def post(device: str = ""):
        engine.start_virtual_camera(device)
        return Response(status_code=204)

    @rt("/virtual-camera/stop")
    def post():
        engine.stop_virtual_camera()
        return Response(status_code=204)

    @rt("/virtual-camera/select")
    def post(device: str = ""):
        engine.select_virtual_camera(device)
        return Response(status_code=204)

    @rt("/avatar/stream")
    async def get():
        async def stream():
            # Face tracking only runs while at least one of these streams is open.
            engine.add_face_subscriber(1)
            try:
                last_seq = -1
                while not engine.closed:
                    seq, version, data = engine.avatar_frame()
                    if seq != last_seq and data:
                        last_seq = seq
                        yield f"event: points\ndata: {version}:{data}\n\n"
                    await asyncio.sleep(STREAM_INTERVAL)
            finally:
                engine.add_face_subscriber(-1)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

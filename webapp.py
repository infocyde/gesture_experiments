"""FastHTML interface. Runs on 127.0.0.1 only and is locked to one launch token."""

from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path

from fasthtml.common import (
    Button, Div, Footer, Form, H1, H2, Header, HttpHeader, Img,
    Label, Li, Link, Main, Meta, Nav, Option, Optgroup, P, RedirectResponse, Response,
    Script, Section, Select, Small, Span, StreamingResponse, Table, Tbody, Td,
    Th, Thead, Title, Tr, Ul, fast_app, to_xml,
)

from starlette.middleware import Middleware
from starlette.requests import Request

from actions import ACTIONS, DESTRUCTIVE_HOLD_SECONDS, GESTURE_HOLD_SECONDS, allowed_for
from avatar_ui import avatar_status, avatar_tab, register_avatar_routes, virtual_camera_panel
from config import RECOGNIZERS
from gesture_logic import TRIGGERS, WAVE


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
COOKIE = "eye_catcher_token"
SSE_INTERVAL = 0.12
VIDEO_INTERVAL = 1 / 30
MAX_CAMERA_INDEX = 63
HTMX_CONFIG = {"metaCharacter": "-", "defaultTimeout": 0, "noSwap": [204, 304, "4xx", "5xx"]}

CAMERA_STATES = {
    "stopped": "Camera off",
    "starting": "Starting camera",
    "running": "Camera on",
    "error": "Camera error",
}


def _same(supplied: str, expected: str) -> bool:
    return secrets.compare_digest(supplied.encode(), expected.encode())


class LocalOnlyGuard:
    """ASGI middleware: refuses requests that aren't from this launch's window.

    Runs before routing, so a refused request's body (an upload, say) is never read.
    """

    def __init__(self, app, token: str, port: int) -> None:
        self.app = app
        self.token = token
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        self.allowed_origins = {f"http://{host}" for host in self.allowed_hosts}

    def problem(self, request: Request) -> str | None:
        # Blocks DNS rebinding: other sites' pages would arrive with their own Host.
        if request.headers.get("host") not in self.allowed_hosts:
            return "Unknown host."
        if request.url.path == "/launch":
            return None
        if not _same(request.cookies.get(COOKIE, ""), self.token):
            return "Open Eye Catcher from the window or link it opened at startup."
        # Blocks cross-site form posts. Browsers always send Origin on POST.
        if request.method not in ("GET", "HEAD") and request.headers.get("origin") not in self.allowed_origins:
            return "Cross-site request blocked."
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":  # none are offered
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http":
            problem = self.problem(Request(scope))
            if problem:
                await Response(problem, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


# ----- fragments (each is re-sent over SSE when its HTML changes) ------------


def tally(snap: dict):
    armed = snap["armed"]
    return Div(
        Div(
            Span(cls="lamp", aria_hidden="true"),
            Div(
                Span("Actions on" if armed else "Actions off", cls="tally-title"),
                Span(
                    "Gestures can press keys and control browsers."
                    if armed
                    else "Preview effects still work. Keys and browser actions are blocked.",
                    cls="tally-note",
                ),
                cls="tally-words",
            ),
            cls="tally-text",
        ),
        Button(
            "Turn off actions" if armed else "Turn on actions",
            hx_post="/armed",
            hx_vals=json.dumps({"armed": "0" if armed else "1"}),
            id="tally-button",
            cls="tally-button",
            aria_pressed="true" if armed else "false",
        ),
        id="tally",
        cls="tally",
        data_armed="true" if armed else "false",
    )


def _camera_options(snap: dict) -> list:
    chosen = snap["camera_index"]
    options = [
        Option(label, value=str(index), selected=index == chosen)
        for index, label in snap["cameras"]
    ]
    if chosen < 0:  # the saved camera is unplugged
        options.insert(0, Option(f"{snap['camera_name']} (not connected)", value="-1", selected=True))
    elif not options:  # cameras couldn't be listed: offer numbers
        options = [
            Option(f"Camera {index}", value=str(index), selected=index == chosen)
            for index in sorted({*range(4), chosen})
        ]
    return options


def camera_panel(snap: dict):
    state = snap["camera_state"]
    busy = state in ("starting", "running")
    return Form(
        Label("Camera", fr="camera-index"),
        Div(
            Select(
                *_camera_options(snap),
                id="camera-index",
                name="camera_index",
                disabled=busy,
                hx_post="/camera/select",
                hx_trigger="change",
            ),
            Button("Stop camera", type="submit", id="camera-button", cls="secondary")
            if busy
            else Button("Start camera", type="submit", id="camera-button"),
            cls="camera-row",
        ),
        Div(
            Small(
                CAMERA_STATES[state],
                cls=f"camera-state state-{state}",
                role="status",
            ),
            Button(
                "Refresh list",
                type="button",
                id="camera-refresh",
                hx_post="/cameras/refresh",
                cls="secondary small",
                title="Look again for connected cameras",
            ),
            cls="camera-foot",
        ),
        id="camera",
        hx_post="/camera/stop" if busy else "/camera/start",
        cls="panel camera",
    )


def readout(snap: dict):
    gesture = snap["gesture_label"]
    action = snap["action"]
    hands = snap["hand_count"]
    progress = snap["progress"]
    if snap["camera_state"] == "error":
        title, detail = "Camera didn't start", "Activity below says what went wrong."
    elif snap["camera_state"] != "running":
        title, detail = "Waiting for the camera", "Start the camera to see gestures."
    elif gesture:
        title = gesture
        verb = f"{action.label[0].lower()}{action.label[1:]}" if action else ""
        if action is None or action.kind == "none":
            detail = "No action assigned."
        elif action.needs_arming and not snap["armed"]:
            detail = f"Actions are off. Select Turn on actions (top right) to {verb}."
        elif progress >= 1:
            detail = f"Done: {action.label}. Lower your hand to use it again."
        else:
            detail = f"Hold still to {verb}."
    elif hands:
        title, detail = "Hand in view", "Make a gesture and hold it."
    else:
        title, detail = "No hand in view", "Raise a hand in front of the camera."
    percent = int(progress * 100)
    diagnostic = snap.get("diagnostic") if snap["camera_state"] == "running" else ""
    return Div(
        H2(title, cls="readout-title"),
        P(detail, cls="readout-detail"),
        # Changes many times a second, so it's hidden from screen readers.
        P(diagnostic, cls="readout-diagnostic", aria_hidden="true") if diagnostic else None,
        Div(
            Div(cls="hold-fill", style=f"width:{percent}%"),
            cls="hold-bar",
            role="progressbar",
            aria_label="Hold progress",
            aria_valuemin="0",
            aria_valuemax="100",
            aria_valuenow=str(percent),
        ),
        id="readout",
        cls="readout",
        aria_live="polite",
    )


def activity(snap: dict):
    entries = snap["log"]
    if not entries:
        return Ul(Li("Nothing yet. Start the camera to begin.", cls="empty"), id="activity", cls="activity")
    return Ul(
        *[
            Li(Span(entry.time, cls="when"), Span(entry.message), cls=f"level-{entry.level}")
            for entry in entries
        ],
        id="activity",
        cls="activity",
    )


FRAGMENTS = {
    "tally": tally,
    "camera": camera_panel,
    "readout": readout,
    "activity": activity,
    "avatar-status": avatar_status,
    "virtual-camera": virtual_camera_panel,
}


# ----- static parts ------------------------------------------------------------


def _hold_note(trigger: str, action_id: str) -> str:
    if trigger == WAVE:
        return "Wave 3 times"
    action = ACTIONS[action_id]
    if action.kind == "none":
        return ""
    return f"Hold {action.hold_seconds:g} s"


def _action_select(trigger: str, current: str):
    groups: dict[str, list] = {}
    for action in ACTIONS.values():
        if not allowed_for(trigger, action):
            continue
        label = action.label + (" (long hold)" if action.destructive else "")
        groups.setdefault(action.group, []).append(
            Option(label, value=action.id, selected=action.id == current)
        )
    return Select(
        *[Optgroup(*options, label=group) for group, options in groups.items()],
        name="action",
        id=f"map-{trigger}",
        hx_post=f"/mapping/{trigger}",
        hx_trigger="change",
        hx_target=f"#row-{trigger}",
        hx_swap="outerHTML",
    )


def mapping_row(trigger: str, current: str, error: str | None = None):
    return Tr(
        Th(Label(TRIGGERS[trigger], fr=f"map-{trigger}"), scope="row"),
        Td(_action_select(trigger, current), Small(error, cls="error") if error else None),
        Td(_hold_note(trigger, current), cls="hold-note"),
        id=f"row-{trigger}",
        cls="destructive" if ACTIONS[current].destructive else None,
    )


def mapping_table(mappings: dict[str, str]):
    return Table(
        Thead(Tr(Th("Gesture", scope="col"), Th("Action", scope="col"), Th("Trigger", scope="col"))),
        Tbody(*[mapping_row(trigger, mappings[trigger]) for trigger in TRIGGERS]),
        cls="mappings",
    )


def recognizer_select(current: str):
    return Div(
        Label("Recognition", fr="recognizer"),
        Select(
            *[Option(label, value=key, selected=key == current) for key, label in RECOGNIZERS.items()],
            id="recognizer",
            name="recognizer",
            hx_post="/recognizer",
            hx_trigger="change",
        ),
        cls="panel",
    )


def page(snap: dict, in_browser: bool):
    browser_warning = (
        P(
            "You opened Eye Catcher in a browser, so closing or force-killing browsers "
            "also closes this page. The camera keeps running; reopen the link from the console.",
            cls="warning",
        )
        if in_browser
        else None
    )
    return (
        Title("Eye Catcher"),
        Header(
            Div(H1("Eye Catcher"), P("Webcam gestures and a face-following avatar", cls="tagline"), cls="brand"),
            Nav(
                Button(
                    "Gestures", id="tab-button-gestures", role="tab", aria_selected="true",
                    aria_controls="tab-gestures", data_tab="gestures", cls="tab",
                ),
                Button(
                    "Avatar", id="tab-button-avatar", role="tab", aria_selected="false",
                    aria_controls="tab-avatar", data_tab="avatar", tabindex="-1", cls="tab",
                ),
                role="tablist",
                aria_label="Sections",
                cls="tabs",
            ),
            tally(snap),
            cls="topbar",
        ),
        P("Lost the connection to Eye Catcher. Reconnecting...", id="offline", cls="offline", hidden=True),
        Main(
            Div(
                Section(
                    Div(
                        Img(data_src="/video", alt="Live camera preview with detected hand points"),
                        Span(cls="corner tl"), Span(cls="corner tr"),
                        Span(cls="corner bl"), Span(cls="corner br"),
                        cls="viewfinder",
                    ),
                    readout(snap),
                    cls="stage",
                ),
                Section(H2("Activity"), activity(snap), cls="log panel"),
                cls="primary",
            ),
            Section(
                camera_panel(snap),
                recognizer_select(snap["recognizer"]),
                Div(
                    H2("Gestures"),
                    P(
                        f"Hold a gesture for {GESTURE_HOLD_SECONDS:g} s to trigger it once. "
                        f"Browser-closing actions need {DESTRUCTIVE_HOLD_SECONDS:g} s. "
                        "Lower your hand before repeating.",
                        cls="help",
                    ),
                    mapping_table(snap["mappings"]),
                    browser_warning,
                    cls="panel",
                ),
                cls="controls",
                aria_label="Settings",
            ),
            id="tab-gestures",
            role="tabpanel",
            aria_labelledby="tab-button-gestures",
            cls="layout",
        ),
        avatar_tab(snap),
        Footer(
            P(
                "Keyboard actions go to whichever app is focused. Camera frames stay on this computer."
            ),
        ),
    )


# ----- app -----------------------------------------------------------------------


def _asset(name: str) -> str:
    """Static file URL with a version, so browsers reload it after an update."""
    return f"/{name}?v={int((STATIC_DIR / name).stat().st_mtime)}"


def _sse(event: str, html: str) -> str:
    data = "\n".join(f"data: {line}" for line in html.splitlines())
    return f"event: {event}\n{data}\n\n"


def create_app(engine, launch_token: str, port: int, in_browser: bool = False):
    app, rt = fast_app(
        default_hdrs=False,
        canonical=False,
        pico=False,
        surreal=False,
        htmx=False,
        secret_key=secrets.token_hex(32),
        static_path=str(STATIC_DIR),
        middleware=[Middleware(LocalOnlyGuard, token=launch_token, port=port)],
        hdrs=(
            Meta(charset="utf-8"),
            Meta(name="viewport", content="width=device-width, initial-scale=1"),
            Meta(name="htmx-config", content=json.dumps(HTMX_CONFIG)),
            Link(rel="icon", href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 16 16%27%3E%3Ccircle cx=%278%27 cy=%278%27 r=%276%27 fill=%27%23cc2638%27/%3E%3C/svg%3E"),
            Link(rel="stylesheet", href=_asset("app.css")),
            Script(src=_asset("vendor/htmx.min.js")),
            Script(src=_asset("avatar.js"), defer=True),
            Script(src=_asset("app.js"), defer=True),
        ),
    )

    @rt("/launch")
    def get(token: str = ""):
        if not _same(token, launch_token):
            return Response("This launch link is out of date. Restart Eye Catcher.", status_code=403)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, launch_token, httponly=True, samesite="strict", path="/")
        return response

    @rt("/")
    def get():
        # Never cached, so asset version numbers in it are always current.
        return *page(engine.snapshot(), in_browser), HttpHeader("Cache-Control", "no-store")

    @rt("/armed")
    def post(armed: str = "0"):
        engine.set_armed(armed == "1")
        return Response(status_code=204)

    @rt("/camera/start")
    def post(camera_index: int = -1):
        if not 0 <= camera_index <= MAX_CAMERA_INDEX:
            engine.add_log(
                "That camera isn't connected. Choose another one, or plug it in "
                "and select Refresh list.", "error",
            )
        else:
            engine.start(camera_index)
        return Response(status_code=204)

    @rt("/camera/select")
    def post(camera_index: int = -1):
        if 0 <= camera_index <= MAX_CAMERA_INDEX:
            engine.select_camera(camera_index)
        return Response(status_code=204)

    @rt("/cameras/refresh")
    async def post():
        await asyncio.to_thread(engine.refresh_cameras)
        return Response(status_code=204)

    @rt("/camera/stop")
    def post():
        engine.stop()
        return Response(status_code=204)

    @rt("/recognizer")
    def post(recognizer: str = ""):
        engine.set_recognizer(recognizer)
        return Response(status_code=204)

    @rt("/mapping/{trigger}")
    def post(trigger: str, action: str = ""):
        if trigger not in TRIGGERS:
            return Response("Unknown gesture.", status_code=404)
        error = engine.set_mapping(trigger, action)
        current = engine.snapshot()["mappings"][trigger]
        return mapping_row(trigger, current, error)

    register_avatar_routes(rt, engine)

    @rt("/events")
    async def get():
        async def stream():
            sent: dict[str, str] = {}
            while not engine.closed:
                snap = engine.snapshot()
                for name, render in FRAGMENTS.items():
                    html = to_xml(render(snap))
                    if sent.get(name) != html:
                        sent[name] = html
                        yield _sse(name, html)
                await asyncio.sleep(SSE_INTERVAL)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @rt("/video")
    async def get():
        async def frames():
            # Each part ends with the next boundary: browsers only show a part
            # once its closing boundary arrives. Unchanged frames are re-sent
            # about once a second so a still image (camera off) still appears.
            yield b"--frame\r\n"
            last_seq, last_sent = -1, 0.0
            loop = asyncio.get_running_loop()
            while not engine.closed:
                seq, jpeg = engine.latest_frame()
                if seq != last_seq or loop.time() - last_sent > 1.0:
                    last_seq, last_sent = seq, loop.time()
                    yield (
                        b"Content-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n--frame\r\n"
                    )
                await asyncio.sleep(VIDEO_INTERVAL)

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    return app

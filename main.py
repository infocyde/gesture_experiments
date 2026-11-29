"""Eye Catcher: start the gesture engine, the local web UI and its window."""

from __future__ import annotations

import argparse
import secrets
import socket
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from config import load_settings
from engine import GestureEngine
from webapp import create_app


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "gesture_recognizer.task"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gesture shortcuts from your webcam.")
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Open the interface in your default browser instead of its own window.",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="With --browser: print the link but don't open a browser.",
    )
    parser.add_argument(
        "--port", type=int, default=0, help="Port on 127.0.0.1 (default: any free port)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=APP_DIR,
        help="Folder for config.json and avatars/ (default: the app folder). "
        "Handy for testing without touching your own settings.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="For testing: play this video file (looped) instead of using a camera.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    config_path = data_dir / "config.json"
    settings, warnings = load_settings(config_path)
    engine = GestureEngine(settings, config_path, MODEL_PATH, avatar_dir=data_dir / "avatars")
    if args.video is not None:
        if not args.video.is_file():
            raise SystemExit(f"Video file not found: {args.video}")
        engine.video_source = args.video
    for warning in warnings:
        engine.add_log(warning, "warn")

    # Bind first so the port is known (and ours) before the app is built.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", args.port))
    port = sock.getsockname()[1]
    token = secrets.token_urlsafe(32)

    use_window = not args.browser
    if use_window:
        try:
            import webview
        except ImportError:
            print("pywebview isn't installed, so opening in your browser instead.")
            use_window = False

    app = create_app(engine, token, port, in_browser=not use_window)
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2)
    )
    server_thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, name="web", daemon=True
    )
    server_thread.start()
    deadline = time.monotonic() + 10
    while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise SystemExit("The local web server didn't start.")

    url = f"http://127.0.0.1:{port}/launch?token={token}"
    try:
        if use_window:
            webview.create_window(
                "Eye Catcher", url, width=1240, height=860, min_size=(760, 600)
            )
            webview.start()
        else:
            print(f"Eye Catcher is running. Open this link if no browser appeared:\n  {url}")
            print("Press Ctrl+C to quit.")
            if not args.no_open:
                webbrowser.open(url)
            while server_thread.is_alive():
                server_thread.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()
        server.should_exit = True
        server_thread.join(timeout=5)


if __name__ == "__main__":
    main()

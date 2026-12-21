"""Optional web interface. The engine never imports this."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .app import create_app
from .site import write_site

__all__ = ["create_app", "serve", "write_site"]


def serve(
    runs: dict[str, Any], port: int = 8321, open_browser: bool = True, host: str = "127.0.0.1"
) -> None:
    import threading
    import webbrowser

    import uvicorn

    app = create_app(runs)
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    print(f"Failure Atlas at {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")


def static_folder() -> Path:
    return Path(__file__).parent / "static"

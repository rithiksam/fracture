"""FastAPI application behind ``fracture serve``."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from ..results import Results
from . import payloads

_KINDS = ("image", "codes", "surface")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "run"


def index_payload(runs: dict[str, Results], live: bool) -> dict:
    return {
        "live": live,
        "runs": [
            {"id": key, "name": r.meta["name"], "models": [m["id"] for m in r.meta["models"]],
             "failures": len(r.failures), "inferences": len(r.evaluations)}
            for key, r in runs.items()
        ],
    }  # fmt: skip


def create_app(results: dict[str, Results]) -> FastAPI:
    runs = {slug(name): r for name, r in results.items()}
    app = FastAPI(title="Fracture", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    viewers: dict[str, payloads.Specimens] = {}
    lock = Lock()

    def run(name: str) -> Results:
        if name not in runs:
            raise HTTPException(404, f"No run called {name}")
        return runs[name]

    def specimens(name: str) -> payloads.Specimens:
        with lock:
            if name not in viewers:
                try:
                    viewers[name] = payloads.Specimens(run(name))
                except RuntimeError as error:
                    raise HTTPException(409, str(error)) from error
        return viewers[name]

    def ladder(name: str, key: str) -> dict:
        parts = key.split("~")
        if len(parts) != 3:
            raise HTTPException(400, "A specimen is written model~sample~artifact")
        viewer = specimens(name)
        if not viewer.viewable:
            raise HTTPException(409, "The volume viewer needs a 3D segmentation run")
        known = {(r["model"], r["sample"], r["artifact"]) for r in run(name).records}
        if tuple(parts) not in known:
            raise HTTPException(404, f"This run has no search for {key}")
        return viewer.get(*parts)

    summaries = lru_cache(maxsize=None)(lambda name: payloads.run_payload(run(name)))
    atlases = lru_cache(maxsize=None)(lambda name: payloads.atlas_payload(run(name)))

    @app.get("/data/index.json")
    def index() -> dict:
        return index_payload(runs, live=True)

    @app.get("/data/{name}/run.json")
    def summary(name: str) -> dict:
        return summaries(name)

    @app.get("/data/{name}/atlas.json")
    def atlas(name: str) -> list:
        return atlases(name)

    @app.get("/data/{name}/specimens/{key}/ladder.json")
    def ladder_steps(name: str, key: str) -> dict:
        return ladder(name, key)["ladder"]

    @app.get("/data/{name}/specimens/{key}/{kind}.nii.gz")
    def specimen_volume(name: str, key: str, kind: str) -> Response:
        if kind not in _KINDS:
            raise HTTPException(404, "Volumes are called image, codes and surface")
        if not (volume := ladder(name, key)[kind]):
            raise HTTPException(404, "This image has no air around it, so there is no surface")
        # Identity encoding: the body is already a .nii.gz file, not a compressed response.
        return Response(volume, media_type="application/octet-stream", headers={"Content-Encoding": "identity"})  # fmt: skip

    films: dict[tuple[str, str], bytes] = {}
    drawing = Lock()

    @app.get("/data/{name}/films/{case}.webp")
    def film(name: str, case: str) -> Response:
        results = run(name)
        saved = getattr(results, "folder", None)
        path = Path(saved) / "films" / f"{case}.webp" if saved else None
        if not re.fullmatch(r"failure_\d+", case):
            raise HTTPException(404, "No such case")
        if path and path.exists():
            data = path.read_bytes()
        else:
            with drawing:
                if (name, case) not in films:
                    try:
                        films[(name, case)] = payloads.film(results, results.case(case))
                    except KeyError as error:
                        raise HTTPException(404, "No such case") from error
                    except RuntimeError as error:
                        raise HTTPException(409, str(error)) from error
                data = films[(name, case)]
        return Response(data, media_type="image/webp", headers={"Cache-Control": "max-age=86400"})

    static = Path(__file__).parent / "static"
    if (static / "index.html").exists():
        app.mount("/", StaticFiles(directory=static, html=True), name="web")
    return app

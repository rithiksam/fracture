"""Export the web interface as plain files that any static host can serve."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

from ..results import Results
from . import payloads
from .app import index_payload, slug


def pick_specimens(results: Results, count: int) -> list[tuple[str, str, str]]:
    """A spread of failures for the 3D viewer: every artifact first, then every model."""
    chosen: list[tuple[str, str, str]] = []
    cases = sorted(
        results.failures,
        key=lambda c: (-(c["outcome"]["persistence"] or 0), c["severity"] - c["damage"]),
    )
    seen: dict[tuple[str, str], int] = {}
    while len(chosen) < min(count, len(cases)):
        best = min(
            (c for c in cases if (c["model"], c["sample"], c["artifact"]) not in chosen),
            key=lambda c: (
                seen.get(("artifact", c["artifact"]), 0),
                seen.get(("model", c["model"]), 0),
                seen.get(("sample", c["sample"]), 0),
            ),
        )
        chosen.append((best["model"], best["sample"], best["artifact"]))
        for kind in ("artifact", "model", "sample"):
            seen[(kind, best[kind])] = seen.get((kind, best[kind]), 0) + 1
    return chosen


def write_site(
    runs: dict[str, Results],
    folder: str | Path,
    specimens: int = 8,
    films: int | None = None,
    progress: Callable[[str], None] = lambda message: None,
) -> Path:
    """Write the site. ``specimens`` per run get the full 3D viewer; each is a few MB."""
    folder = Path(folder)
    static = Path(__file__).parent / "static"
    if not (static / "index.html").exists():
        raise FileNotFoundError("The web interface has not been built. Run `npm run build` in web/")
    shutil.copytree(static, folder, dirs_exist_ok=True)
    keyed = {slug(name): r for name, r in runs.items()}
    data = folder / "data"
    data.mkdir(exist_ok=True)
    (data / "index.json").write_text(json.dumps(index_payload(keyed, live=False)))
    for key, results in keyed.items():
        target = data / key
        (target / "films").mkdir(parents=True, exist_ok=True)
        (target / "atlas.json").write_text(json.dumps(payloads.atlas_payload(results)))
        summary = payloads.run_payload(results)
        viewer = payloads.Specimens(results, keep=1)
        available = pick_specimens(results, specimens) if viewer.viewable else []
        hero = tuple(summary["hero"].split("~")) if summary["hero"] else None
        if available and hero:
            # The opening view lets the visitor switch networks on the same scan and artifact.
            searched = {(r["model"], r["sample"], r["artifact"]) for r in results.records}
            twins = [(m["id"], *hero[1:]) for m in results.meta["models"] if m["id"] != hero[0]]
            front = [hero, *(t for t in twins if t in searched)]
            rest = [s for s in available if s not in front]
            available = [*front, *rest][: max(specimens, len(front))]
        summary["specimens"] = ["~".join(s) for s in available]
        summary["films"] = len(results.failures) if films is None else films
        (target / "run.json").write_text(json.dumps(summary))
        for number, specimen in enumerate(available, 1):
            progress(f"{results.meta['name']}: 3D specimen {number}/{len(available)}")
            made = viewer.get(*specimen)
            place = target / "specimens" / "~".join(specimen)
            place.mkdir(parents=True, exist_ok=True)
            (place / "ladder.json").write_text(json.dumps(made["ladder"]))
            (place / "image.nii.gz").write_bytes(made["image"])
            (place / "codes.nii.gz").write_bytes(made["codes"])
            if made["surface"]:
                (place / "surface.nii.gz").write_bytes(made["surface"])
        wanted = results.failures if films is None else results.failures[:films]
        for number, case in enumerate(wanted, 1):
            path = target / "films" / f"{case['id']}.webp"
            saved = Path(getattr(results, "folder", "")) / "films" / path.name
            if saved.exists():
                shutil.copy(saved, path)
            elif not path.exists():
                path.write_bytes(payloads.film(results, case))
            if number % 50 == 0 or number == len(wanted):
                progress(f"{results.meta['name']}: film {number}/{len(wanted)}")
    return folder

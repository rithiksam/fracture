"""One look for every figure: the near-black, orange and teal of the banner."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

INK = "#FAF7F3"
MUTED = "#A2A4AB"
RULE = "#2B2E36"
PAPER = "#0E0F13"
#: Image panels sit one step above the page. Tissue stops short of white so contours stand out.
FILM, TISSUE = "#14161B", "#DCDBD8"

#: The two states of a prediction, as in the banner: teal while it holds, orange once it breaks.
HOLDS, BREAK = "#1EDFDB", "#F66832"

#: Model identity, in fixed order. Checked for color-blind separation on PAPER. The legend names
#: them, because the first two are close to the colors of the two states.
MODELS = ("#F66832", "#14B3AF", "#9B7DF5")

#: Error map: what still holds, what was lost, and tissue that was never there.
CORRECT, LOST, INVENTED, ALWAYS_WRONG = HOLDS, BREAK, "#A78BFA", "#8A8C93"
ERROR_COLORS = {1: CORRECT, 2: LOST, 3: INVENTED, 4: ALWAYS_WRONG, 5: ALWAYS_WRONG}
#: The annotation is neither state. A region that Fracture picked out is not one either.
TRUTH, REGION = INK, "#A78BFA"

#: Share intact, none to all. One hue; the brighter the cell, the more has broken.
FRAGILITY = LinearSegmentedColormap.from_list(
    "fragility", ["#F66832", "#D25A2C", "#A84B28", "#7E3C25", "#552D22", "#1B1D22"]
)

_registered = False


def _register() -> None:
    global _registered
    if not _registered:
        for font in resources.files("fracture.assets.fonts").iterdir():
            if font.name.endswith(".ttf"):
                with resources.as_file(font) as path:
                    font_manager.fontManager.addfont(str(path))
        _registered = True


@contextmanager
def look():
    _register()
    with plt.rc_context(
        {
            "font.family": ["Fracture Sans", "DejaVu Sans"],
            "font.size": 9.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "svg.fonttype": "path",
            "lines.solid_capstyle": "round",
            "lines.linewidth": 2,
        }
    ):
        yield


def model_colors(results) -> dict[str, str]:
    ids = [m["id"] for m in results.meta["models"]]
    if len(ids) > len(MODELS):
        raise ValueError(f"Figures compare up to {len(MODELS)} models at a time, got {len(ids)}")
    return dict(zip(ids, MODELS, strict=False))


def verdict(broken: bool) -> str:
    """The color of a prediction in this state."""
    return BREAK if broken else HOLDS


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255


def heading(figure, title: str, subtitle: str = "", x: float = 0.04, top: float = 0.0) -> None:
    """Title and subtitle at a fixed physical distance from the top edge."""
    height = figure.get_figheight()
    figure.text(x, 1 - (0.36 + top) / height, title, fontsize=15, fontweight="bold", va="center")
    if subtitle:
        figure.text(x, 1 - (0.64 + top) / height, subtitle, fontsize=9.5, color=MUTED, va="center")

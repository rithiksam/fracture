"""One look for every figure: film-dark image panels on a pale lightbox."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources

import matplotlib

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

INK = "#14222E"
MUTED = "#586A78"
RULE = "#CFDAE1"
PAPER = "#F6F9FA"
FILM = "#0B1722"
#: The moment of failure. Used for nothing else.
BREAK = "#CF3A2B"

#: Model identity, in fixed order. Checked for color-blind separation on PAPER.
MODELS = ("#1B62A8", "#BF7A00", "#0B9C8B")
MODEL_DASHES = ("-", "-", "-")

#: Error map. Missing and extra tissue are opposites, so they get opposite hues.
LOST, INVENTED, CORRECT, ALWAYS_WRONG = "#FF6A4D", "#4DB8FF", "#E9F1F5", "#8C9CA8"
ERROR_COLORS = {1: CORRECT, 2: LOST, 3: INVENTED, 4: ALWAYS_WRONG, 5: ALWAYS_WRONG}
#: Contours on top of grayscale anatomy.
TRUTH, PREDICTED = "#F5D04E", "#58C7F3"

#: Tolerance, low to high. One hue; dark means fragile.
FRAGILITY = LinearSegmentedColormap.from_list(
    "fragility", ["#7A1D14", "#B23A2A", "#D97A63", "#EDB9A9", "#F3E4DF", "#EEF2F4"]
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


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255


def heading(figure, title: str, subtitle: str = "", x: float = 0.04, top: float = 0.0) -> None:
    """Title and subtitle at a fixed physical distance from the top edge."""
    height = figure.get_figheight()
    figure.text(x, 1 - (0.36 + top) / height, title, fontsize=15, fontweight="bold", va="center")
    if subtitle:
        figure.text(x, 1 - (0.64 + top) / height, subtitle, fontsize=9.5, color=MUTED, va="center")

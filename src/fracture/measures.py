"""Measures of how an image looks, to record next to every damaged image Fracture makes.

Name one under ``measures`` in an experiment file, for example
``measures: {efc: "fracture.measures:efc"}``. Each value lands in ``evaluations.csv`` as
``measure:<name>``. A measure never changes the search.
"""

from __future__ import annotations

import numpy as np


def efc(image: np.ndarray) -> float:
    """Entropy focus criterion over the whole field of view, from 0 (focused) to 1 (flat).

    Atkinson et al., IEEE Transactions on Medical Imaging 1997, computed as MRIQC computes it
    (``mriqc.qc.anatomical.efc``) but without a mask, on the magnitude of the image. Motion
    spreads signal into ghosts and smears edges, which raises it. On MR-ART's moving scans,
    its rise over the same person's still scan ranks them as neuroradiologists do, with a
    Spearman correlation of 0.65 (``experiments/real_motion``).
    """
    values = np.abs(np.asarray(image, dtype=np.float64)).ravel()
    count = values.size
    total = np.sqrt((values**2).sum())
    if count < 2 or not total:
        return float("nan")
    worst = np.sqrt(count) * np.log(1.0 / np.sqrt(count))
    return float(np.sum((values / total) * np.log((values + 1e-16) / total)) / worst)

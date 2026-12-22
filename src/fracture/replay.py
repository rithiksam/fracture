"""Re-run a saved failure from its recorded parameters and check that it still happens."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .types import Sample

if TYPE_CHECKING:  # pragma: no cover
    from .results import Results


def find_sample(dataset: Any, sample_id: str) -> Sample:
    names = getattr(dataset, "names", None)
    if names is not None:  # avoids loading every volume to find one
        for index, name in enumerate(names):
            if name.split(".nii")[0] == sample_id:
                return dataset[index]
    for index in range(len(dataset)):
        if dataset[index].id == sample_id:
            return dataset[index]
    raise KeyError(f"The dataset has no sample {sample_id!r}")


def replay(results: Results, case: dict[str, Any], tolerance: float = 5e-3) -> dict[str, Any]:
    """Returns arrays and metrics of the re-run, plus what matched the record.

    The perturbation is rebuilt from the saved parameters, not the seed, so a case stays
    reproducible even if the way parameters are drawn changes in a later version.
    """
    lab, dataset = results.lab()
    model = next((m for m in lab.models if m.id == case["model"]), None)
    if model is None:
        raise KeyError(f"The lab has no model {case['model']!r}")
    sample = find_sample(dataset, case["sample"])
    perturbation = lab.profile.perturbations[case["artifact"]]
    image = perturbation.apply(sample, case["parameters"])
    clean, broken = lab.infer(model, [sample.image, image], sample.affine)
    baseline = lab.baseline(model, sample, clean)
    criterion = lab.task.criterion(
        case["criterion"]["metric"], case["criterion"]["threshold"], results.meta["labeled"]
    )
    values = lab.judge(broken, baseline, sample, perturbation, case["parameters"], criterion)
    return {
        "sample": sample,
        "image": image,
        "baseline": baseline,
        "prediction": broken,
        "perturbation": perturbation,
        "values": values,
        "damage": values["damage"],
        "still_fails": bool(values["damage"] > criterion.threshold),
        "same_input": sample.content_hash() == case["sample_hash"],
        "same_model": model.fingerprint() == case["model_fingerprint"],
        "same_damage": bool(np.isclose(values["damage"], case["damage"], atol=tolerance)),
    }

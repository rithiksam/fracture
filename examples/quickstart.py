"""Fracture from Python, on the two networks and four brain tumor scans that ship with the package."""

from fracture import Fracture, SegmentationTask
from fracture.datasets import demo_dataset
from fracture.demo import load
from fracture.profiles import MRIProfile

lab = Fracture(
    model=[load("plain"), load("hardened")],  # or your own torch.nn.Module
    task=SegmentationTask(
        {"Whole tumor": [1, 2, 3], "Tumor core": [2, 3], "Enhancing tumor": [3]}, output="regions"
    ),
    profile=MRIProfile(["noise", "ghosting", "missing_modality"]),
)

results = lab.scan(
    dataset=demo_dataset(),
    failure_threshold=0.20,
    metric="dice_drop",
    seed=42,
)

# "tolerance" is the severity an average case survives, from 0 to 1.
print(results.summary()[["model", "artifact", "broke", "cases", "tolerance"]].round(2))
print(results.comparison()[["artifact", "a", "b", "difference", "p_adjusted"]].round(3))

first = results.failures[0]
print(f"\nEasiest failure: {first['model']}, {first['artifact_title'].lower()} {first['physical']}")

results.export("./results")
# results.visualize()  # opens the Failure Atlas

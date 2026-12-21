# Writing your own artifact

An artifact is a class with three methods. This one simulates a dead receive coil: signal falls
away on one side of the head.

```python
import numpy as np
from fracture.perturb import Perturbation, register


class DeadCoil(Perturbation):
    name, title = "dead_coil", "Dead coil"
    quantity, unit = "signal lost at the edge", "%"
    maximum = 1.0

    def draw(self, sample, rng):
        return {"side": int(rng.integers(2))}

    def at(self, severity, drawn, sample):
        return {**drawn, "loss": self.physical(severity)}

    def apply(self, sample, params):
        ramp = np.linspace(0, 1, sample.shape[0], dtype=np.float32)
        if params["side"]:
            ramp = ramp[::-1]
        gain = 1 - params["loss"] * ramp**2
        return sample.image * gain[None, :, None, None]

    def describe(self, severity):
        return f"{self.physical(severity):.0%}"


register(DeadCoil, "mri")
```

Put it in the file that holds your loaders and name `dead_coil` in the config. It is registered
when the loaders are imported.

Rules that keep failures reproducible:

- `draw` is the only place that may use randomness, and only through `rng`.
- `at` returns plain numbers, strings and lists. They are saved as JSON and are all that `replay`
  gets.
- At severity 0 the image must be unchanged, and a small severity must be a small change. Small
  as the model sees it, after normalization: under zero-skipping normalization, 0.0001 in a voxel
  that was exactly zero is a large change. If your artifact goes through an FFT or resampling, wrap
  its output in `fracture.perturb.mri.keep_empty(sample.image, out)`.
- If the anatomy moves, set `spatial = True` and implement `warp`, so that the reference moves too.

# Using a recipe in training

`fracture harden` turns a model's failures into an augmentation recipe. Artifacts that break the
model early get more weight, and severities are drawn around where it breaks.

```python
from fracture.harden import Recipe

recipe = Recipe.load("recipe.yaml")
augmented = recipe(sample, np.random.default_rng(step))  # a fracture.Sample in, one out
```

Build the recipe from scans that are in neither the training set nor the evaluation set.

# Regression suites

`fracture pack` writes a `*.fracture.json` file, which pytest collects by itself:

```
fracture pack -r results -o tests/unet.fracture.json
pytest
```

It holds two kinds of cases. **Guards** are severities the model survives today: breaking one fails
the test run. **Known** failures may be fixed but do not fail the run. To test a new model against
an old suite: `fracture test tests/unet.fracture.json --config new.yaml`.

# Configuration

An experiment is one YAML file. Paths are relative to it.

```yaml
name: Brain tumors
task:
  type: segmentation
  output: regions          # sigmoid channels per region; "labels" for softmax over classes
  regions:                 # region name -> label values in the ground truth
    Whole tumor: [1, 2, 3]
    Enhancing tumor: [3]
profile: mri               # or image
models:
  - id: unet
    loader: "models.py:load"        # file.py:function or package.module:function
    args: {weights: weights/unet.pt}
  - id: exported
    onnx: model.onnx
    preprocess: zscore_nonzero      # none, unit, zscore, zscore_nonzero, imagenet
    activation: sigmoid             # softmax, sigmoid, none
    divisor: 16                     # pad every axis to a multiple of this
dataset:
  images: imagesTs                  # a folder of NIfTI files
  labels: labelsTs                  # optional
  channels: [FLAIR, T1w, T1Gd, T2w]
failure: {metric: dice_drop, threshold: 0.2}
artifacts:                          # a list of names, or name: maximum
  motion: {maximum: 12, movements: 2}
  noise: 0.5
search: {strategy: adaptive, resolution: 0.025, verify: 2}
min_baseline: 0.5
batch_size: 4
workers: 4                          # threads that damage images; fewer use less memory
measures: {efc: "fracture.measures:efc"}  # recorded for every damaged image; see Measures
credit: "Scans from ..., CC-BY 4.0" # shown under the Failure Atlas, for data that asks for credit
seed: 42
output: results
```

Only `task`, `models` and `dataset` are required. Unknown keys are errors.

## Models

A loader returns any of: a `torch.nn.Module`, a `fracture.ModelAdapter`, or a function that takes
a batch `(N, C, *spatial)` as a NumPy array and returns probabilities. To control preprocessing
from Python, return an adapter:

```python
from fracture import TorchModel


def load(weights):
    net = build_my_network()
    net.load_state_dict(torch.load(weights, map_location="cpu"))
    return TorchModel(
        net,
        "my-model",
        preprocess="zscore_nonzero",
        activation="sigmoid",
        trained_on=open("train_ids.txt").read().split(),
    )
```

`trained_on` is optional and worth setting: Fracture refuses to test a model on samples it was
trained on. It matches sample ids and image hashes, so it cannot recognize a second scan of the same
patient. Split by patient before you train.

PyTorch models run on the fastest device found. Set `FRACTURE_DEVICE=cpu` to choose another.

Artifacts are applied to raw intensities, before the model's preprocessing, because that is where
they happen on a scanner.

A model that has to know where each voxel is in the scanner, such as one that resamples every
scan to a standard grid first, sets `uses_affine = True` on its adapter. Its `forward` then
receives the voxel-to-world matrix of each image along with the batch.

## Datasets

A loader returns anything with `__len__` and `__getitem__` that yields a `fracture.Sample`, an
`(image, target)` pair, or a dict with `image` and `label`. Images are `(C, *spatial)`. Give the
object a `names` list to let `replay` find one case without reading every volume.

Motion and ghosting follow the array axis the scanner stepped through between shots (the
phase-encoding axis) when a sample has it in `meta["phase_axis"]`. A `dataset: {images: ...}`
folder reads it from the BIDS sidecar next to each image, the same name ending in `.json`.
In your own loader, `fracture.datasets.phase_axis(sidecar, affine)` reads it.

## Failure metrics

| Task | Metrics |
|---|---|
| Segmentation | `dice_drop`, `iou_drop`, `surface_dice_drop`, `volume_change`, `hd95_rise`, and any of them for one region, for example `dice_drop:Enhancing tumor` |
| Classification | `label_flip`, `confidence_drop` |
| Detection | `f1_drop`, `recall_drop` |
| Any, without labels | `disagreement` |

## Searches

| Option | Meaning | Default |
|---|---|---|
| `strategy` | `adaptive` or `exhaustive` | `adaptive` |
| `resolution` | Width of the final interval around the breaking point | 0.025 |
| `coarse` | Severities in the first sweep | 5 |
| `verify` | Fresh random draws used to confirm a failure | 2 |
| `caution` | How hard to look for failures below the first one found | 1.0 |
| `budget` | Most inferences one search may use | 24 |
| `levels` | Grid size for `exhaustive`, or the severities themselves, such as `[0.1, 0.5, 1]` | 10 |

## Measures

A measure is a function that takes an image as `(C, *spatial)` and returns a number. Fracture
records it for every clean and damaged image, as `measure:<name>` in `evaluations.csv`, and it
never changes the search. Name a function in your own file, `quality.py:sharpness`, or a
built-in one:

| Measure | Meaning |
|---|---|
| `fracture.measures:efc` | Entropy focus criterion over the whole image, as MRIQC computes it without its mask. Higher looks more smeared or ghosted |

Recorded next to each breaking point, a measure says how bad the image looked when the model
broke, which can be set against the range real scans reach. The
[real motion](../experiments/real_motion) study does this with `efc`.

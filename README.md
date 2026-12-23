![Fracture. Find exactly where your AI breaks.](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/brand/banner.png)

Fracture finds the smallest change to a scan that breaks your segmentation model, shows you where
the prediction went wrong, and saves the failure as a test you can run again.

It is built for 3D medical imaging, and also handles 2D segmentation, classification and
detection.

```
pip install fracture-ai
fracture demo
```

The demo needs no download. It breaks two brain tumor networks on the MRI of four real patients
and opens the Failure Atlas in your browser. Cut the brain open, then drag the damage up and watch
the network lose the tumor while it stays sure of itself. Switch to the hardened network and, at
the same noise, it still finds the whole tumor.

![The Failure Atlas: a real patient's brain cut open, with the tumor the network lost under noise in orange and what it still finds in teal](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/atlas_demo.png)

## Three tumor networks, pushed until they break

We trained U-Net, SegResNet and Swin-UNETR the same way on brain tumor MRI from the Medical
Segmentation Decathlon. Then Fracture searched for the breaking point of each, under eight
artifacts, on 100 patients that none of them had seen: 2,088 searches and 17,287 inferences.

![The enhancing tumor of one patient as U-Net segments it, clean and with 24% noise](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/brain_3d.png)

SegResNet scores second best on clean scans and is the least robust. Swin-UNETR survives 1.5
points more of the severity range (95% interval 0.2 to 2.7). The largest single gap is a missing
sequence: take FLAIR away and SegResNet breaks on every scan, Swin-UNETR on 55%.

Confidence gives no warning. Between 71% and 85% of failures, depending on the network, come with
confidence in the normal range for clean scans. Under noise, a failed prediction is more confident
than a correct one.

Training on the failures cut the U-Net's broken searches from 98 to 33 on 44 more unseen patients,
and cost 0.026 of clean Dice. Simulated head motion up to 12 mm broke nothing, which says more
about the simulator than about the networks. The [experiment page](https://github.com/rithiksam/fracture/tree/main/experiments/breaking_point)
explains that, covers structure size and the cost of the search, and describes a problem with the
dataset: its 484 volumes come from 293 brains, and 94 pairs are the same scan with different
labels.

## Checked against real head motion

Every artifact in Fracture is simulated, so we checked one against the real thing. MR-ART
(OpenNeuro ds004173) scanned the same people holding still and then nodding on cue. We ran
FastSurfer, a widely used brain segmentation network, on all 345 scans of 115 people, and on
Fracture's motion applied to 40 of the still scans. The questions and how to answer them were
committed before any of FastSurfer's results were looked at.

![FastSurfer's cortex on a still scan, on the same person nodding, and under Fracture's motion that looks as damaged](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/motion_cortex.png)

The scans' own records turned up a bug first. Fracture's motion, taken from TorchIO, smeared
these scans from head to foot, but the scanner steps from front to back between shots. Fracture
now reads that axis from each scan's BIDS sidecar.

Then the comparison. At the same visible damage, real nodding changes FastSurfer's
segmentation by about a quarter as much as Fracture's motion does, beyond what a still rescan
changes; a check that needs no rescan puts it at 0.6. Fracture breaks FastSurfer at 1 mm for
34 of 40 people. None of the 126 real moving scans that look less damaged than that failed,
and 28 of the 104 that look worse did. So Fracture's breaking points under motion are
pessimistic. It does rank the scans as real motion does (Spearman 0.80), finds the same weakest
structure, the cortex, and correctly predicts that FastSurfer knows when it fails: its
certainty alone picks out the failed real scans with an area under the curve of 0.996.

![FastSurfer's damage against visible damage, real scans and simulated motion](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/motion_damage.svg)

To read your own breaking points against what real scans reach, record visible damage with
`measures: {efc: "fracture.measures:efc"}`. The [study](https://github.com/rithiksam/fracture/tree/main/experiments/real_motion)
has all five questions, what was changed before the results and what was checked after.

## Does fixing what it finds help?

We trained a small 3D U-Net to outline the hippocampus, let Fracture find its weaknesses on 30
other patients, and retrained the same network with augmentation built from those failures. Then we
tested both on 50 patients that neither the networks nor the search had seen.

| | Plain | Hardened |
|---|---|---|
| Dice on clean scans | 0.878 | 0.890 |
| Searches that found a failure | 270 of 400 | 40 of 400 |
| Severity an average case survives | 71% | 98% |

![Share of cases still intact as severity rises, for eight artifacts](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/hippocampus_model_comparison.svg)

The difference in severity survived is 27.5 points (95% interval 25.9 to 29.0, same 50 patients).
Both networks are tested on the same kinds of simulated artifact that the recipe trains on, so
this shows that the loop works, not that the network is ready for a scanner it has never met. The
[experiment page](https://github.com/rithiksam/fracture/tree/main/experiments/hippocampus) has the steps and how patients were kept apart.

The plain network also shows why confidence is a poor alarm. As its damage approaches total, its
confidence climbs back to normal:

![Confidence against Dice lost for both networks](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/hippocampus_silent_failures.svg)

## Which part of the scan did it?

A heat map can suggest an answer. Fracture runs the experiment: it damages and repairs blocks of
the image until it has a small region whose damage still causes the failure, and a small region
whose repair undoes it. No block of either can be dropped. Here, cleaning the right 1% of the
tissue cuts the Dice lost from 0.220 to 0.120, and the case passes again.

![The smallest damage that causes a failure and the smallest repair that undoes it](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/hippocampus_localize.png)

## Harmless alone, not together

Real scans rarely have one problem at a time. Fracture takes two artifacts, each at 80% of a
severity the network survives, and applies both. The hardened network shrugs off nearly everything
above, yet a spike and noise together break it on all six demo scans:

![Share of cases broken by pairs of artifacts](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/hippocampus_compound.svg)

## Not only scans

The same search works on photographs. We took three ImageNet classifiers and 100 validation photos
that none of them was trained on. Blurring by 1.2% of the image width is enough to flip half of
MobileNetV3's correct answers. ConvNeXt-T survives 9.9 points more of the severity range than
MobileNetV3 (95% interval 7.7 to 12.2, the 66 photos both get right).

![Share of photos still classified correctly as severity rises](https://raw.githubusercontent.com/rithiksam/fracture/main/docs/figures/classifiers_model_comparison.svg)

## Use it on your model

```python
from fracture import Fracture, SegmentationTask
from fracture.profiles import MRIProfile

lab = Fracture(
    model=my_network,  # torch.nn.Module, ONNX file or any function
    task=SegmentationTask({"Tumor": 1}),
    profile=MRIProfile(),
)
results = lab.scan(dataset=my_scans, failure_threshold=0.20, metric="dice_drop", seed=42)

results.export("./results")  # tables, figures, report, replayable cases
results.visualize()  # the Failure Atlas
```

Or describe the experiment in a file, which also makes every failure replayable later:

```
fracture scan --config experiment.yaml
fracture serve --results ./results
```

See [examples](https://github.com/rithiksam/fracture/tree/main/examples) and the [configuration reference](https://github.com/rithiksam/fracture/blob/main/docs/configuration.md).

## What you can ask

| Question | Command |
|---|---|
| Where does each model break? | `fracture scan -c experiment.yaml` |
| Which model is more robust, and is the gap real? | `fracture compare --runs run_a run_b` |
| Does this failure still happen? | `fracture replay --case failure_0004` |
| Which part of the image caused it? | `fracture localize --case failure_0004` |
| Which artifacts are harmless alone and break it together? | `fracture compound` |
| What should I train on? | `fracture harden --model unet` |
| Did my new model get worse? | `fracture pack`, then `pytest` |
| Can I share the atlas? | `fracture site -r results` writes a static website |

## How it works

For each model, scan and artifact, Fracture looks for the lowest severity at which the prediction
fails.

- **Artifacts are physical.** Motion in millimeters, noise relative to signal, missing sequences,
  misregistration, ghosting, spikes, bias field, resolution loss. Built on TorchIO, except
  motion, which moves the head between the scanner's phase-encoding lines, as a real scanner
  records it.
- **The search adapts.** A coarse sweep, then refinement around the first failure and wherever a
  hidden failure could still fit. Models sometimes break, recover and break again, which plain
  bisection gets wrong: 16 of 831 broken cases did so in the brain tumor experiment. Checked
  against a grid of 40 severities, the search was exact on all 296 curves with 6.8 inferences
  each.
- **Voxels without data stay empty.** Skull-stripped scans and sequences that cover only part of
  the head store missing data as exact zeros. Every artifact keeps them at zero, because
  normalization would otherwise count leftover values there as tissue.
- **Failures are confirmed** with fresh random draws before they are reported.
- **Survivors count.** Cases that never break are treated as censored, so a robust model is not
  penalized for having few failures to average.
- **A failure is a set of saved numbers**, along with the model fingerprint, sample, seed and
  software versions. Replaying it does not depend on a random number generator.
- **No ground truth, no accuracy claims.** Without labels, Fracture measures disagreement with the
  clean prediction and says so everywhere.

The details and the statistics are in [docs/method.md](https://github.com/rithiksam/fracture/blob/main/docs/method.md). To add an artifact, see
[docs/extending.md](https://github.com/rithiksam/fracture/blob/main/docs/extending.md).

## Limits

Artifacts are simulated on reconstructed images, not on raw scanner data. Only motion has been
checked against real damage so far, for one network, and there the simulation was harsher than
reality. Fracture is a tool for finding weaknesses worth checking. It does not certify a model
for clinical use.

## License

Apache-2.0 for the code. The demo volumes and the brain tumor scans come from the Medical
Segmentation Decathlon (Antonelli et al., Nature Communications 2022) under CC-BY-SA 4.0, and the
figures that show those scans carry the same license. The brain tumor scans originate in BraTS 2016
and 2017 (Menze et al., IEEE TMI 2015; Bakas et al., Scientific Data 2017). The figures use
[Geologica](https://fonts.google.com/specimen/Geologica) under the Open Font License. The scan in the banner is
an illustration, not a result.

# The breaking point of brain tumor segmentation models

Three network architectures, trained the same way on the same scans, then pushed until they fail.

```
./run.sh
```

runs everything in order. Finished steps are skipped and interrupted scans resume. It downloads
7.6 GB and takes several hours on a laptop with a GPU.

## Questions, fixed before the results

1. Which architecture is the most sensitive to motion, and to each other artifact?
2. Are small structures more fragile than large ones?
3. Does confidence stay high when the prediction has failed?
4. Does the adaptive search save inference, and what does it miss?
5. Does training on the failures it finds reduce failures on new scans?

`analysis.py` answers them from the saved tables and writes `answers.json`.

## Data

Task01 of the [Medical Segmentation Decathlon](http://medicaldecathlon.com) (CC-BY-SA 4.0): 484
labeled volumes with FLAIR, T1w, T1Gd and T2w sequences, from BraTS 2016 and 2017.

**They are not 484 patients.** `duplicates.py` compares brain outlines between all pairs. 316 of
the volumes share their outline with at least one other volume, which leaves 293 distinct brains.
In 114 pairs the images are the same scan included twice, and 94 of those pairs carry different
labels. The other matches look like repeat visits of one patient.

The cutoff is not a judgment call. The closest match of a volume overlaps it either by less than
0.966 or by more than 0.998, with nothing in between.

A random split of this dataset puts some patients on both sides. Here every volume with a match
goes to training, and each evaluation set holds one scan per patient:

| Split | Volumes | Used for |
|---|---|---|
| train | 316 | Training all networks |
| search | 24 | Finding the U-Net's weaknesses, and the study of the search itself |
| heldout | 100 | The headline result |
| confirm | 44 | Checking the hardened network, and nothing else |

## Models

| Name | Design | Parameters |
|---|---|---|
| U-Net | Plain convolutional encoder and decoder | 1.4 M |
| SegResNet | Residual encoder with a light decoder | 4.7 M |
| Swin-UNETR | Shifted-window transformer encoder | 3.9 M |

All come from MONAI and share data order, crops, loss, schedule and number of steps. Only the peak
learning rate differs: 0.0008 for the transformer and 0.002 for the others, a conventional choice
that was not tuned.

## Scans

| Config | Cases | Search | Purpose |
|---|---|---|---|
| `dense.yaml` | 16 from search | Grid of 40 severities | Ground truth for question 4 |
| `heldout.yaml` | 100 held out | Adaptive | Question 1 and the Failure Atlas |
| `grid.yaml` | 100 held out | Grid of 10 severities, up to 24,000 inferences | Questions 2 and 3 |
| `weakness.yaml` | 24 from search | Adaptive | The recipe |
| `confirm.yaml` | 44 confirm | Adaptive | Question 5 |

A case fails when the mean Dice over the three nested tumor regions drops by more than 0.2 from
the same network's result on the clean scan. Cases with a clean Dice below 0.5 are left out and
counted, because a prediction that starts out wrong cannot be broken. That limit was set on the
search patients before any scan ran: the U-Net falls below it on 4 of 24, mostly tumors with a tiny
core.

## Results

`answers.json` holds the numbers for the five questions, from 55,763 inferences across the five
scans.

### Clean scans

| | U-Net | SegResNet | Swin-UNETR |
|---|---|---|---|
| Mean Dice, 3 regions | 0.678 | 0.707 | 0.713 |
| Whole tumor | 0.757 | 0.789 | 0.805 |
| Tumor core | 0.660 | 0.696 | 0.688 |
| Enhancing tumor | 0.615 | 0.632 | 0.642 |
| Scans with clean Dice of at least 0.5, of 100 | 84 | 86 | 91 |

### 1. Architectures

Each cell is the share of the tested range that an average case survives. A case that never
breaks counts as 100%.

| Artifact | Tested up to | U-Net | SegResNet | Swin-UNETR |
|---|---|---|---|---|
| Motion | 12 mm | 100% | 100% | 100% |
| Ghosting | intensity 2 | 80% | 83% | 80% |
| Spike | 1.5× peak | 95% | 90% | 90% |
| Bias field | 11× | 90% | 93% | 93% |
| Resolution loss | 12 mm slices | 95% | 95% | 99% |
| Noise | 50% of signal | 75% | 69% | 73% |
| Missing modality | whole sequence | 81% | 74% | 82% |
| Misregistration | 20 mm | 86% | 83% | 82% |

![Share of cases still intact as severity rises, per artifact and network](../../docs/figures/brain_model_comparison.svg)

Of the 24 paired comparisons, 4 hold after correcting for all of them:

- Ghosting: SegResNet survives 3.1 points more than U-Net (p = 0.049).
- Noise: U-Net survives 5.0 points more than SegResNet (p = 0.018).
- Missing modality: U-Net survives 6.7 points more than SegResNet (p = 0.010), and Swin-UNETR 7.3
  points more (p = 0.038).

Averaged over artifacts, U-Net and Swin-UNETR both survive 88% of the range and SegResNet 86%.
Swin-UNETR is ahead of SegResNet by 1.5 points (95% interval 0.2 to 2.7, 83 paired cases), and
U-Net and Swin-UNETR cannot be told apart. SegResNet has the second best Dice on clean scans and
is the least robust, so the clean ranking does not predict the robust one.

**Motion broke nothing.** No network failed on any of the 100 scans, up to 12 mm of movement. On the
grid scan the median Dice lost at 12 mm is 0.022 and the 90th percentile 0.079. No case lost more
than 0.19 at any severity. This says more about the simulation than about the networks. TorchIO
builds the moved image so that the center of k-space, which carries most of the contrast, comes from
the position the head started in. The result is ringing at edges over an image that is otherwise
intact. The answer to "which architecture is most sensitive to motion" is none of these, under this
simulator, and a real motion-corrupted scan could still break all three.

Checking the simulator against real head motion later found two more reasons
([real motion](https://github.com/rithiksam/fracture/tree/main/experiments/real_motion)): TorchIO
splits k-space along the last array axis, which need not be the axis the scanner stepped through
between shots, and with two movements the simulated image never looks as damaged as a real
nodding head. The results above come from that simulator. BraTS does not record the
phase-encoding axis, so for these scans Fracture still uses it.

### 2. Small structures

From the grid scan, which evaluates every region at the same 10 severities. A region breaks when
its own score drops by more than 0.2. Correlation is between the region's volume and the severity
it survives, averaged over artifacts and networks.

| Region | Scans | Median volume | Dice: Spearman ρ | Surface Dice: Spearman ρ |
|---|---|---|---|---|
| Whole tumor | 90 | 80 ml | 0.39 (0.22 to 0.53) | 0.10 (−0.08 to 0.30) |
| Tumor core | 89 | 28 ml | 0.48 (0.29 to 0.63) | 0.41 (0.21 to 0.58) |
| Enhancing tumor | 77 | 12 ml | 0.42 (0.20 to 0.64) | 0.39 (0.17 to 0.62) |

Smaller structures break sooner, but part of that is arithmetic. Shifting an edge by one voxel
costs a small region more Dice than a large one. Surface Dice measures the boundary within a
fixed tolerance and has no such bias. For the whole tumor the effect disappears under surface
Dice. For the tumor core and the enhancing tumor it stays, so the networks really do lose small
regions sooner. By Dice, enhancing tumors in the smallest third survive 78% of the range and
those in the largest third 87%.

### 3. Confidence

Confidence here is the mean probability the network gives its own answer, over every voxel it
called tumor on either the clean or the damaged scan. A failure is silent when that number stays
above the 5th percentile of the network's confidence on clean scans.

| | U-Net | SegResNet | Swin-UNETR |
|---|---|---|---|
| Failures that are silent | 74% | 85% | 71% |
| Median confidence, clean | 0.932 | 0.929 | 0.917 |
| Median confidence, failed | 0.915 | 0.920 | 0.899 |
| AUROC of low confidence as an alarm | 0.60 (0.55 to 0.64) | 0.45 (0.40 to 0.48) | 0.58 (0.54 to 0.63) |

![Confidence against Dice lost, for every inference of the grid scan](../../docs/figures/brain_silent_failures.svg)

Yes, confidence stays high. An alarm based on low confidence is close to chance overall, and for
SegResNet it does worse than chance. It depends on the artifact. Spike and ghosting failures do
lower confidence (AUROC 0.76 to 0.87). Noise reverses it: a prediction that has failed under noise
is more confident than one that has not (AUROC 0.10 to 0.21). Every failure under noise is silent
for U-Net, and 99.7% for SegResNet.

### Which sequence matters

Each case of the missing-modality artifact loses one sequence, chosen by its seed, and the same
sequence for all three networks. Share of cases that broke:

| Sequence lost | Scans | U-Net | SegResNet | Swin-UNETR |
|---|---|---|---|---|
| FLAIR | 22 | 80% | 100% | 55% |
| T1Gd | 25 | 75% | 88% | 76% |
| T2w | 26 | 32% | 31% | 19% |
| T1w | 18 | 0% | 0% | 17% |

SegResNet breaks whenever FLAIR goes, which is where Swin-UNETR's lead on this artifact comes from.
None of the networks needs T1w much. The groups are small, so read these as directions rather than
precise rates.

### 4. The search

Ground truth comes from `dense.yaml`: 296 searches on the search patients, each evaluated at 40
severities. 120 of them broke, and in 2 the damage fell back below the limit after crossing it.
Each method below replays the same curves, so the comparison costs no extra inference. A search
is exact when it lands on the same breaking point as the 40-level grid.

| Method | Inferences per search | Exact | Worst error | Failures missed | Both non-monotonic cases right |
|---|---|---|---|---|---|
| Grid of 40 | 40 | 100% | 0 | 0 | yes |
| Grid of 10 | 10 | 74% | 0.075 | 0 | no |
| Grid of 5 | 5 | 66% | 0.175 | 0 | no |
| Bisection | 3.2 | 99.3% | 0.275 | 1 | no |
| Adaptive, the default | 6.8 | 100% | 0 | 0 | yes |

The adaptive search matches a 40-level grid with 83% fewer inferences. Bisection is cheaper and
nearly as accurate, but it assumes damage only grows and was wrong both times it did not. With
caution set to 0.25 or lower, the adaptive search gets one of the two wrong as well.

On the 100 held-out patients the adaptive search used 17,287 inferences against 20,880 for the
grid of 10, while resolving breaking points four times more finely. The two disagree on whether a
case breaks in 3 of 2,088 searches. In two of them the adaptive search missed a narrow peak that
the grid happened to test: U-Net on BRATS_262 losing a sequence crossed the limit only at 70%
(0.205) and was back to 0.10 at 80%, and SegResNet on BRATS_023 under resolution loss crossed at
90% and dropped to 0.19 at 100%. The first sweep tests every 20% and stepped over both. In the
third, the grid missed a failure at 92.5%, between two of its levels. Across the held-out set, 16
of the 831 cases that broke passed again at some higher severity.

### 5. Hardening

`fracture harden` turned the weakness scan of the U-Net into `recipe.yaml`, which weighs noise
(0.26) and ghosting (0.25) highest and leaves motion out, since motion never broke it. The hardened
U-Net was trained from scratch with the same data order, crops, schedule and seeds, and with one
artifact from the recipe applied to half the training examples. It was tested once, on the 44
confirmation patients.

| | U-Net | Hardened U-Net |
|---|---|---|
| Mean Dice on clean scans | 0.651 | 0.624 |
| Searches that found a failure | 98 of 280 | 33 of 288 |
| Severity an average case survives | 88% | 95% |

![The same comparison for the confirmation patients](../../docs/figures/brain_hardening.svg)

The hardened network survives 7.8 points more of the severity range (95% interval 5.7 to 10.0, 35
paired cases). After correcting for 8 comparisons the gain holds for noise (24 points, p < 0.001),
ghosting (12 points, p < 0.001) and bias field (6 points, p = 0.05). Missing modality gains 11
points but does not clear the correction (p = 0.08).

It costs accuracy. Dice on clean scans falls by 0.026 (95% interval 0.016 to 0.036) and is lower on
36 of 44 patients, most of it in the enhancing tumor (0.594 to 0.547). The hippocampus network in
the [demo experiment](../demo) gained a little clean Dice from the same procedure, so the cost is
not a rule. Here it is real, and whether it is worth paying depends on the scanner.

The gain is measured with the simulators the recipe trained on. It shows that the network learned
to handle these artifacts, not that it now handles real scanner faults.

### Beyond the five questions

The Failure Atlas opens on U-Net and BRATS_484. With 24% noise the enhancing tumor's Dice falls
from 0.90 to 0.55, while the network's confidence stays at 91%, inside its normal range.

![The showcase failure: original, damaged, predictions before and after, and what changed](../../docs/figures/brain_failure_anatomy.png)

![The same scan as noise rises from none to the maximum, with the damage curve](../../docs/figures/brain_degradation.gif)

`fracture compound` took six held-out scans and applied every pair of artifacts, each at 80% of a
severity the network survives alone. 98 of the 504 combinations broke. Ghosting is in most of the
worst pairs: with spike or with misregistration added, it breaks Swin-UNETR on 4 of the 6 scans.
Six scans are enough to point at pairs worth a proper test, not to rank the networks.

![Share of cases broken by two artifacts together](../../docs/figures/brain_compound.svg)

`fracture localize` on that failure finds that it needs almost all of the noise. The damage is only just over the limit there, and every block of the 98%
that causes the failure is needed. The repair is small: cleaning 1% of the tissue, around the
tumor, undoes it.

![The damage that causes the showcase failure and the repair that undoes it](../../docs/figures/brain_localize.png)

## Corrections

The first complete run reported that SegResNet broke under 0.3 mm of motion on BRATS_025. The
damage hardly grew from 0.3 mm to 2.4 mm, which is not how motion behaves. Half of that scan's
brain has no FLAIR data and is stored as exact zeros. TorchIO's FFT left values like 0.0001 there
even with no motion at all, and normalization that skips zeros counted them as tissue. The network
saw an input that differed by up to four standard deviations.

Six of the 100 held-out scans, three of the 44 confirmation scans and 45 training scans have such
empty regions. Since then, artifacts leave voxels without data at zero and move empty regions with
the data. `tests/test_perturb.py` checks this for every MRI artifact, on the input as the network
sees it. Every scan here and the hardened network were redone after the fix. The three plain
networks never saw a simulated artifact during training, so they were kept.

## What this can and cannot show

- Volumes are resampled to 2 mm and the networks are compact. The Dice values are not comparable
  with BraTS leaderboards, which are measured at 1 mm.
- One training run per architecture. Differences between networks include the luck of that run, so
  they describe these networks and not every network of that design.
- Artifacts are simulated on reconstructed images.
- The recipe trains on the same artifact simulators that the confirmation scan uses.

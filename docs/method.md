# How Fracture measures a breaking point

## The question

For one model, one sample and one artifact: what is the lowest severity at which the model
fails? A failure is a metric crossing a limit you choose, for example losing more than 0.2 Dice
compared with the same model's prediction on the clean scan.

Every case is measured against its own clean baseline. Samples the model already gets wrong when
clean (below `min_baseline`) are left out, because nothing can break a prediction that starts out
broken. They are listed in `skipped.csv`.

## Severity

Severity runs from 0 to 1 and has a physical meaning at every point: 12 mm of head movement, 50%
noise relative to signal, 20 mm between two sequences. `fracture artifacts mri` prints the scales.
You can change a maximum in the config; runs with different maxima refuse to be compared.

A perturbation has three parts:

| Part | What it does |
|---|---|
| `draw` | Picks the random details once: which way the head moved, where the spike landed. |
| `at` | Scales those details to a severity and returns plain numbers. |
| `apply` | Turns numbers into an image. Same input and numbers, same output. |

Because the random details are drawn once per case, a sweep from 0 to 1 is a continuous path: the
same movement, growing. And because `apply` is pure, the saved numbers are the failure. A case
does not depend on a seed being interpreted the same way by a later version.

## Search

Testing a fixed grid is expensive, and its answer is only as fine as the grid. Bisection is cheap
and assumes that damage only grows with severity. It does not: models break, recover, and break
again.

The adaptive search does three things.

1. **Sweep.** Five evenly spaced severities in one batch.
2. **Refine.** Halve the interval between the last pass and the first failure until it is 0.025
   wide. Also halve any lower interval where a failure could still hide. For damages *a* and *b*
   at the ends of an interval of width *w*, a curve no steeper than *L* can reach at most
   (*a* + *b* + *Lw*) / 2 in between. If that is above the limit, the interval gets a look. *L* is
   the steepest slope seen so far on this curve, times `caution`.
3. **Verify.** Repeat the failing severity with fresh random draws. If most of them pass, the
   failure was a fluke of one draw and the search moves up to the next failing severity.

*L* is an estimate, so "nothing fails below this" is strong evidence and not a proof. The
[search study](../experiments/breaking_point) measures how often it is wrong.

Two numbers come out: the lowest severity that failed on the searched draw (`breaking_point`) and
the lowest severity where most draws failed (`verified_at`).

## Averages that include survivors

Some cases never break. Averaging only the ones that did would make a robust model look worse,
since only its weakest cases would count. Fracture treats these as censored data:

- **Share intact** at each severity counts every case. These are the curves in
  `model_comparison.svg`, with Wilson 95% intervals.
- **Severity survived** is the area under that curve. A case that never broke counts as 100%.
- The **median** is reported only when at least half of the cases broke.

Models are compared on the same cases with the same random draws, using a paired sign-flip
permutation test, with Holm's correction over all comparisons in the run.

## Without ground truth

If the dataset has no labels, the clean prediction becomes the reference. The numbers then mean
*disagreement with the clean prediction*, and every title, axis and report says so. Fracture never
calls it accuracy.

## Where it failed

Each failure is compared with the clean prediction voxel by voxel: still correct, lost, invented,
or wrong even when clean. The last group is kept apart so that a model's ordinary mistakes are not
blamed on the artifact. Spatial artifacts move the anatomy, so the reference moves with it.

The kind of failure is named from measurements: **vanished**, **shrunk**, **overgrown**,
**hallucinated**, **fragmented** or **displaced**.

## Silent failures

A failure is silent when the model's confidence is still at or above the 5th percentile of its own
confidence on clean scans. Nothing in the output would have warned you.

## Which part of the image did it

`fracture localize` answers two questions about one failure by delta debugging over image blocks:

- **Cause:** the smallest damaged region that is enough to make the model fail.
- **Cure:** the smallest region whose repair makes the model pass again.

Both are found by running the model on composites of the clean and the damaged image, so they are
experiments and not attributions. They are minimal in the sense that no single block can be left
out, which does not rule out a smaller set elsewhere.

## Compound fractures

`fracture compound` takes pairs of artifacts at 80% of a severity the model survives alone, and
applies both. Cases that fail are reported only if each half was confirmed to pass by itself.

## Simulation limits

Artifacts are simulated on reconstructed magnitude images, not on raw k-space from a scanner. They
follow the physics closely enough to rank weaknesses and to find failures worth checking. They do
not replace testing on real degraded scans, and nothing here is evidence that a model is safe for
clinical use.

Motion has two forms. When a dataset records the scan's phase-encoding axis in
`sample.meta["phase_axis"]`, Fracture simulates what the scanner records: the head holds a
position between movements, each position fills the k-space lines acquired while it held, along
that axis, and the result is the magnitude image. `movements` sets how many times the head moves
(2 by default). Checked against real scans of people nodding on cue, two movements never look
as damaged as the real thing, and ten do; see
[experiments/real_motion](https://github.com/rithiksam/fracture/tree/main/experiments/real_motion).

When the axis is unknown, as in BraTS, Fracture uses TorchIO's k-space compositing with one
correction. TorchIO 1.2 rotates about the world origin, so for a volume whose origin sits in a
corner, a pure 10° rotation also shifts the head by 14.8 mm. Fracture centers the volume first, so
that "10 mm of movement" means 10 mm. TorchIO splits k-space along the last array axis, which need
not be the axis the scanner stepped through between shots.

A voxel that is exactly zero in a sequence holds no data: it is outside the brain after skull
stripping, or outside that sequence's coverage. Real artifacts happen before either, so the
simulations leave those voxels at zero, and an artifact that moves a sequence moves its empty
region with it. This matters more than it looks. Normalization that skips zeros, the BraTS
convention, counts a voxel holding 0.0001 as tissue. Before this rule, TorchIO's FFT round trip at
zero motion left such values in a BraTS scan whose FLAIR covers half the brain, the network's input
changed by up to four standard deviations, and the search reported a breaking point at 0.3 mm of
motion that had nothing to do with motion.

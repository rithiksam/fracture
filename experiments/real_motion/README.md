# Real head motion: does Fracture's simulation predict it?

Every artifact in Fracture is simulated. This experiment checks the simulation against real
damage. MR-ART (Nárai et al., *Scientific Data* 2022, OpenNeuro ds004173, CC0) scanned 148
adults three times in one session: holding still, then twice while nodding their head on
cue, a little and then more. Each scan was rated by neuroradiologists from 1 (clinically
good) to 3 (bad).

The network is FastSurfer (Henschel et al., *NeuroImage* 2020; v2.6.1, Apache 2.0), a widely
used whole-brain segmentation. It is run through its own code; `check.py` confirms that the
adapter gives the same labels as FastSurfer's command line.

## Questions, fixed before the results

1. How much does real head motion change FastSurfer's segmentation, and which structures
   change most?
2. Does simulated motion damage the same structures, in the same order?
3. At the same visible damage, does simulated motion change FastSurfer as much as real
   motion does?
4. Does a person's breaking point under simulated motion predict how much their real motion
   scans change?
5. Is FastSurfer's own confidence lower on the scans it gets wrong?

## Definitions, fixed before the results

- **People.** Everyone with all three scans whose still scan was rated 1: 115 of 148. Their
  order is a fixed shuffle (`data.subjects()`, seed 42), so any prefix is a random sample.
- **Structures.** Cortex, white matter, hippocampus, amygdala, thalamus, caudate, putamen,
  pallidum, lateral ventricles, cerebellum and brainstem, left and right together
  (`fastsurfer.STRUCTURES`).
- **Reference.** MR-ART has no manual labels. The reference for a person is FastSurfer's
  segmentation of their own still scan. A moving scan is compared with it after a rigid
  alignment of the images (`register.py`); a simulated scan needs none.
- **Damage.** 1 minus the mean Dice of the eleven structures against the reference. Per
  structure: 1 minus its Dice, and its volume change in percent.
- **Retest floor.** Two scans of a still head never agree perfectly. The floor is the median
  damage of moving scans the radiologists rated 1. Real damage is reported both as measured
  and above the floor.
- **Failure.** Damage above the floor by more than 0.05.
- **Visible damage.** How much worse a scan looks, without any network: its entropy focus
  criterion (EFC, as MRIQC defines it, on the raw scan) minus that of the person's still
  scan. Before anything else used it, this was checked against the radiologists: across the
  230 moving scans its Spearman correlation with their rating is 0.65 (MRIQC's own EFC,
  computed after bias correction: 0.62).
- **Simulated motion.** Fracture's `motion` artifact, two movements at random times with
  random directions (ten, after the change below), with k-space split along the scan's
  phase-encoding axis (front to back here; see below). Seed 42. Swept at five levels on the
  still scans of the first 40 people.
- **Range of the sweep.** Its top level is the smallest of 2, 3, 4, 6, 8 and 12 mm at which
  the median simulated visible damage reaches the 90th percentile of the real "more motion"
  scans. This uses images only.

### Changed before any of FastSurfer's results were looked at

The range rule found no level. Two movements never look as damaged as real nodding: over
the first 40 people the median visible damage rises to 0.0091 at 2.2 mm and then levels off,
at 0.0109 by 6 mm. That is the median of the real "some motion" scans (0.011). The real
"more motion" scans have a median of 0.022 and a 90th percentile of 0.041. More amplitude
cannot close the gap, because with two movements the block of k-space that holds the
center, a third of it, always comes from a head in its first position.

MR-ART's participants nodded 5 times in "some motion" and 10 times in "more motion".
Fracture's motion now takes a number of movements. Measured on the first 6 people
(`quality.py movements`), the median visible damage with ten is 0.017 at 1 mm, 0.027 at
2 mm, 0.039 at 4 mm and 0.051 at 8 mm, so the rule gives 6 mm. The sweep uses ten movements
at 0.5, 1, 2, 4 and 6 mm, denser at the low end, where most real scans fall.

The sweep also records the visible damage of every scan it gives FastSurfer, so question 3
compares each real scan with the simulated scans of the same person, interpolated between
these five levels, rather than with a separate simulation. Nothing else changed.

## What the scanner's records changed

The sidecars say every scan is a sagittal 3D MPRAGE from a Siemens Prisma with in-plane phase
encoding along the rows, front to back. In such a sequence each shot reads all partitions
for one phase-encoding step, so a head that moves between shots corrupts blocks of
front-to-back lines. Fracture's motion came from TorchIO, which splits k-space along the
last array axis: on these scans that is the readout, head to foot, along which nothing can
move between lines. Fracture now reads the phase axis from `sample.meta["phase_axis"]`
when a scan has one, splits k-space along it and returns the magnitude image, as the
scanner does. Ghosting uses the same axis.

![One person's still scan, the same head nodding, Fracture's motion along the phase axis and Fracture 0.1's along the last axis](../../docs/figures/motion_direction.png)

## Results

FastSurfer segmented all 345 scans of the 115 people, and all 230 moving scans were aligned to
the person's still scan. The sweep gave FastSurfer 200 simulated scans: five levels for each of
40 people. The retest floor is 0.075, the median damage of the 10 moving scans rated 1 (middle
half 0.070 to 0.081). Every number below is in `results/answers.json`.

![FastSurfer's cortex on one person's still scan, on their nodding scan, and under Fracture's motion at the same visible damage](../../docs/figures/motion_cortex.png)

### 1. How much real motion changes FastSurfer

| Rated | Scans | Damage, median | Failed | Cortex Dice, median |
|---|---|---|---|---|
| 1, clinically good | 10 | 0.075 | 0 | 0.87 |
| 2 | 65 | 0.079 | 0 | 0.86 |
| 3, bad | 155 | 0.095 | 28 | 0.82 |

Most of what changes in a scan rated 1 or 2 is what any second scan changes. All 28 failures
are scans the radiologists rated bad, and the cortex changes most at every rating.

### 2. The same structures?

Partly. The cortex changes most under both kinds of motion and the cerebellum least, and the
order of the eleven structures agrees with a Spearman correlation of 0.70. In between they
differ: after the cortex, real motion changes the amygdala and the lateral ventricles most,
simulated motion the white matter and the hippocampus. The real values include what a still
rescan changes in each structure, drawn as a tick.

![Damage per structure, real against simulated at the same visible damage](../../docs/figures/motion_structures.svg)

### 3. As much damage, at the same visible damage?

No. Simulated motion changes FastSurfer much more than real motion that looks as bad. Of the 80
moving scans of the 40 simulated people, 72 look no worse than 6 mm of simulated motion and
are compared; 8 look worse and are left out. Above the retest floor, real motion changes
FastSurfer by a median of 0.015 (middle half 0.005 to 0.030). Simulated motion that looks as
damaged changes it by 0.065 (0.038 to 0.109). Scan by scan, the real damage is a median of 0.25
of the simulated. The two rank the scans alike, with a Spearman correlation of 0.80.

![FastSurfer's damage against visible damage, for real scans and for simulated motion](../../docs/figures/motion_damage.svg)

In terms of the breaking point: Fracture breaks FastSurfer at 1 mm for 34 of the 40 people,
where its scans look 0.017 worse than the still scan. None of the 126 real moving scans that
look better than that failed, and 28 of the 104 that look worse did. The real failures look a
median of 0.042 worse, more than twice as bad.

### 4. Does a person's breaking point predict their real damage?

No. The breaking points lie close together, a median of 0.80 mm (middle half 0.72 to 0.91).
Their Spearman correlation with the damage of the same person's "more motion" scan is 0.07, and
-0.11 once visible damage is accounted for. Visible damage alone correlates with that damage
at 0.76.

### 5. Is FastSurfer less sure when it is wrong?

Yes. Against the person's still scan, FastSurfer's mean certainty over the brain fell by a
median of 0.042 on the scans that failed and 0.006 on the others. The fall separates them with
an area under the ROC curve of 0.996.

## Checked after the results

Two checks were added after reading the answers above, so they carry less weight.

**Without the retest floor.** The answer to question 3 subtracts a floor measured on 10 scans,
and those scans moved a little too, which would make the floor too high and the real damage
above it too small. Within one person, the rise in damage from the "some motion" scan to the
"more motion" scan does not depend on the floor, if both scans share it. For the 32 people with
both scans in range, the real rise is a median of 0.015 and the rise that simulated motion
predicts for the same change in visible damage 0.025. The real rise is the smaller one for 24
of the 32 (sign test, p = 0.007). By this measure the real damage is about 0.6 of the
simulated, not 0.25; either way, the simulation is harsher than the real thing.

**Certainty alone.** A user has no still scan to compare with. FastSurfer's mean certainty by
itself separates the real scans that failed with an area under the curve of 0.996, and the
simulated scans that broke (154 of 200) with 0.988. On this question, the simulation predicted
reality: FastSurfer's failures under motion are not silent.

## What it means for Fracture

- Fracture's motion is pessimistic about FastSurfer. Its breaking points come at motion that
  real scans survive, so a breaking point is a warning to check, not a prediction of how
  often real scans will fail. Recording visible damage with each scan
  (`measures: {efc: "fracture.measures:efc"}`) lets you set a breaking point against what real
  scans reach.
- It ranks scans in the right order, finds the structure that suffers most, and tells whether
  the network will know it is wrong.
- A person's breaking point under simulated motion said nothing about their real scans.
- This study does not say why the simulation is harsher. Real nodding turns the head mostly
  about one axis, while the simulation moves it in random directions, and visible damage may
  rise differently in the two. Neither was tested.

All of this is one network, one scanner (a Siemens Prisma at one site), one sequence and one
kind of movement, nodding on cue. The reference is FastSurfer's own segmentation of the still
scan, so the study measures how far motion moves FastSurfer, not how accurate it is.

## Running it

```
python fetch.py          # MR-ART, 4.5 GB, into ~/.cache/fracture/mr-art
git clone --depth 1 --branch v2.6.1 https://github.com/Deep-MI/FastSurfer.git ~/.cache/fracture/fastsurfer/FastSurfer
python fetch.py --fastsurfer   # the three checkpoints, checked against their published MD5s
python check.py          # the adapter against FastSurfer's command line
python real.py           # FastSurfer on all 345 scans
python quality.py real && python quality.py simulated && python quality.py movements
python register.py
fracture scan sim.yaml   # FastSurfer on simulated motion
python analysis.py
python figures.py        # also copies what this page shows to docs/figures
```

FastSurfer also needs `yacs`, `h5py` and `requests`.

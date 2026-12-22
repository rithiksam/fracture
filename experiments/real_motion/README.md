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
  random directions, with k-space split along the scan's phase-encoding axis (front to back
  here; see below). Seed 42. Swept at five levels on the still scans of the first 40 people.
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
```

FastSurfer also needs `yacs`, `h5py` and `requests`.

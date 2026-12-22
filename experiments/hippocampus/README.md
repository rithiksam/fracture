# Does training on Fracture's recipe help?

This experiment builds two hippocampus networks, one of them hardened on Fracture's recipe, and
measures them on patients that nothing else has used. They were the networks of `fracture demo`
up to version 0.1; the demo now uses the brain tumor networks of `../breaking_point`.

```
python experiments/hippocampus/build.py                  # train, search, harden, export
fracture scan -c experiments/hippocampus/heldout.yaml    # the result below
```

The data is Task04 of the [Medical Segmentation Decathlon](http://medicaldecathlon.com)
(CC-BY-SA 4.0), downloaded on the first run: 260 labeled crops of the hippocampus from T1-weighted
MRI.

## Splitting by patient

The dataset does not say that its volumes come in pairs, the left and right hippocampus of one
person. The numbering gives it away, and `pairs.py` checks it:

| Neighbors | Pairs | Mean correlation | Typical brightness ratio |
|---|---|---|---|
| 1 and 2, 3 and 4, ... | 90 | 0.65 | 1.03 |
| 2 and 3, 4 and 5, ... | 91 | 0.49 | 1.34 |

Our first split was random, and 18 of its 50 held-out volumes had their other side in training. The
current one keeps patients together:

| Split | Volumes | Patients |
|---|---|---|
| Training, both sides labeled | 180 | 90 |
| Weakness search, one side labeled | 30 | 30 |
| Held out, one side labeled | 50 | 50 |

## Steps

1. Train a small residual U-Net (`nets.py`).
2. Scan it on the 30 search patients and turn the failures into `recipe.yaml`: which artifacts to
   train on, how often, and up to what severity.
3. Train the same network again from the same initial weights, on the same schedule, with the
   recipe.
4. Scan both on the 50 held-out patients.

Both scans use the same artifact simulators as the recipe. The result says that the loop fixes the
weaknesses it finds. It does not say how the networks behave on real degraded scans.

## Result

The numbers are in the [main README](../../README.md#does-fixing-what-it-finds-help). Here each row
is an artifact and each cell a severity, shaded by the share of the 50 held-out patients still
intact. A spike breaks all 50 for the plain network, half of them by 30% of the range. The hardened
network loses 6 to the same artifact.

![Share of patients still intact at each severity, for both networks](../../docs/figures/hippocampus_robustness_fingerprint.svg)

The Failure Atlas opens on hippocampus_286. A spike at 0.262× peak, about a sixth of the
strongest tested, drops the plain network's Dice on the posterior hippocampus from 0.92 to 0.53.
It misses one side of the structure and adds tissue on the other.

![The posterior hippocampus of one patient, clean and with the spike](../../docs/figures/hippocampus_3d.png)

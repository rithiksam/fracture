"""Which hippocampus volumes come from the same patient? The dataset does not say.

    python experiments/hippocampus/pairs.py

If volumes 1 and 2 are the two sides of one head, they share a scanner and a brightness scale, and
volumes 2 and 3 do not. Comparing the two kinds of neighbor settles it.
"""

import numpy as np
from scipy import ndimage

from fracture.datasets import MSDDataset


def main():
    look, level = {}, {}
    for sample in MSDDataset("Task04_Hippocampus"):
        image, number = sample.image[0], int(sample.id.split("_")[1])
        small = ndimage.zoom(image, [24 / n for n in image.shape], order=1)
        look[number] = (small - small.mean()) / small.std()
        level[number] = np.log(np.median(image))
    print(f"{'neighbors':22s} pairs  correlation  brightness ratio")
    for name, first in (("1 and 2, 3 and 4, ...", 1), ("2 and 3, 4 and 5, ...", 0)):
        pairs = [(k, k + 1) for k in look if k % 2 == first and k + 1 in look]
        correlation = np.mean([(look[a] * look[b]).mean() for a, b in pairs])
        ratio = np.exp(np.median([abs(level[a] - level[b]) for a, b in pairs]))
        print(f"{name:22s} {len(pairs):5d}  {correlation:11.2f}  {ratio:16.2f}")


if __name__ == "__main__":
    main()

`demo.npz` holds four patients from Task01 of the Medical Segmentation Decathlon (Antonelli
et al., Nature Communications 2022): the four MRI sequences averaged to 2 mm, the labels, and
the brain surface taken from the 1 mm T1 scan. They are shared under the same license,
CC-BY-SA 4.0. `demo_plain.npz` and `demo_hardened.npz` are the U-Nets of
`experiments/breaking_point`, trained on other patients of that task.
`package_demo.py` there writes all of these files.

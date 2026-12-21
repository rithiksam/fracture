#!/bin/sh
# The whole experiment, in order. Finished steps are skipped and interrupted scans resume.
set -e
cd "$(dirname "$0")"

[ -f split.json ] || python data.py
[ -f duplicates.json ] || python duplicates.py
for net in unet segresnet swinunetr; do
  [ -f "weights/$net.pt" ] || python train.py "$net"
done

# How good is the adaptive search? Measured on scans kept out of the headline result.
[ -f dense/run.json ] || fracture scan -c dense.yaml --no-figures
python search_study.py

# The headline: the breaking points, then the same scans on a fixed grid.
[ -f heldout/run.json ] || fracture scan -c heldout.yaml
[ -f grid/run.json ] || fracture scan -c grid.yaml --no-figures

# Turn the U-Net's failures on the search split into a recipe, retrain, and check it on scans
# that neither network nor the recipe has touched.
[ -f weakness/run.json ] || fracture scan -c weakness.yaml --no-figures
[ -f recipe.yaml ] || fracture harden --model U-Net -r weakness -o recipe.yaml
[ -f weights/unet_hardened.pt ] || python train.py unet --recipe recipe.yaml --name unet_hardened
[ -f confirm/run.json ] || fracture scan -c confirm.yaml
[ -f heldout/compound.csv ] || fracture compound -r heldout --samples 6
fracture localize -r heldout --case failure_0132 --figure heldout/figures/localize.png

python analysis.py

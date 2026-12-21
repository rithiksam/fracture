# Three ImageNet classifiers

```
fracture scan -c experiments/classifiers/scan.yaml
```

`scan.yaml` says where to get the photos. It takes about half an hour on a laptop CPU.

The models are torchvision's ResNet-50, ConvNeXt-T and MobileNetV3 with their default weights. The
photos are 10 from each of the 10 classes of [Imagenette](https://github.com/fastai/imagenette), a
subset of ImageNet. Imagenette reshuffles ImageNet's training and validation images, so the config
keeps only files from the ImageNet validation set. Without that filter the models would be tested on
photos they were trained on.

A case breaks when a photo the model classified correctly gets a wrong label among all 1,000
ImageNet classes.

| Model | Correct when clean | Severity survived |
|---|---|---|
| ConvNeXt-T | 79 of 100 | 70% |
| ResNet-50 | 76 of 100 | 67% |
| MobileNetV3 | 76 of 100 | 61% |

ConvNeXt-T against MobileNetV3 differs by 9.9 points on the 66 photos both classify correctly (95%
interval 7.7 to 12.2).

After 196 of the 1,356 breaks (14%), the model was right again at some higher severity. A search that
assumes damage only grows would misplace some of those breaking points.

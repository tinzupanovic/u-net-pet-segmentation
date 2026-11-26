# Pet Segmentation: U-Net from Scratch to Transfer Learning

A PyTorch semantic segmentation project on the **Oxford-IIIT Pet** dataset. I first
built a U-Net from scratch to understand the encoder, decoder, skip connections,
and pixel-level loss. I then compared it with a U-Net using an ImageNet-pretrained
ResNet18 encoder and investigated both model failures and incorrect annotations.

The project began as a step-by-step notebook. The finished experiment code is now
available as a package, while the original learning walkthrough is preserved.

![Held-out test prediction comparison](results/figures/test_comparison.png)

## Results

Both models trained for **three segmentation epochs**. Checkpoints were selected
by validation macro IoU before evaluating all **3,669 held-out test images**.

| Model | Selected epoch | Parameters | Validation mIoU | Test mIoU | Test mean Dice |
|---|---:|---:|---:|---:|---:|
| Scratch U-Net | 2 | 31,031,875 | 0.3935 | 0.3901 | 0.4913 |
| ResNet18 U-Net | 3 | 14,342,403 | 0.7668 | **0.7733** | **0.8606** |

| Model | Pet IoU | Background IoU | Border IoU |
|---|---:|---:|---:|
| Scratch U-Net | 0.4834 | 0.6807 | 0.0062 |
| ResNet18 U-Net | **0.8634** | **0.9250** | **0.5314** |

The scratch model largely missed the border class. The pretrained version learned
much stronger silhouettes and boundaries within the same segmentation-epoch budget.
This is a comparison of two practical approaches, **not an isolated pretraining
ablation**: encoder architecture, initialization, normalization, and learning rates differ.
Three epochs do not establish the scratch model's best possible performance.

Recorded metrics and their precision/provenance are in [results/metrics.json](results/metrics.json).
Per-class test values and test mean Dice were displayed to four decimals in the
notebook; the export preserves that precision rather than inventing extra digits.
These are the completed notebook experiments, not results from a new package training run.

## Dataset and protocol

- Dataset: [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/).
- Train/validation: 80/20 split of the official `trainval` set, split seed 42;
  **2,944 training / 736 validation** examples.
- Test: the official separate split, with no image IDs shared with `trainval`.
- Input: RGB, resized to **256 × 256**, converted to float32 in [0, 1].
- Target: nearest-neighbor resizing and integer class indices, shape `[B, H, W]`.
- Batch size: 8. Loss: unweighted cross-entropy on raw logits.
- Evaluation: intersections and unions accumulated over the entire split;
  per-class IoU, Dice, precision, recall, and unweighted three-class means.
- A class absent from predictions and targets receives zero. The per-image means
  used for failure ranking are not averaged to produce the dataset-level mIoU.
- No annotation exclusions or post-test tuning were used for the reported scores.

| Class ID | Meaning | Original trimap label |
|---|---|---:|
| 0 | Pet | 1 |
| 1 | Background | 2 |
| 2 | Border / uncertain boundary region | 3 |

The original dataset describes its third label as an uncertain/not-classified
region. This project deliberately learns it as a separate class.

## Architectures

**Scratch U-Net** — two padded 3 × 3 convolutions and ReLU per block; encoder
widths 64/128/256/512; 1024-channel bottleneck; max pooling; learned transposed-
convolution upsampling; concatenated skips; final 1 × 1 three-class classifier.
AdamW uses learning rate 0.001 and weight decay 0.01.

**ResNet18 U-Net** — ImageNet-pretrained ResNet18 feature extractor, with its
classification pooling/head removed. The new decoder uses the same `DoubleConv`
block and skip concatenations. All parameters are fine-tuned: encoder learning
rate 0.0001, decoder learning rate 0.001, AdamW weight decay 0.01. ImageNet mean/std
normalization is inside the model and is saved with its state. No classification
center crop is applied to the segmentation inputs.

The architecture and state-dictionary names are preserved from the notebook, so
both existing notebook checkpoints load directly into the extracted model files.

## Project structure

```text
src/pet_segmentation/
  models/
    blocks.py          # Shared DoubleConv
    unet.py            # Scratch UNet
    resnet_unet.py     # ResNet18UNet
  data.py              # RGB/mask preprocessing, dataset splits, loaders
  metrics.py           # Integer confusion counts and segmentation metrics
  engine.py            # One training epoch and evaluation
  checkpoints.py       # Save/load and notebook-checkpoint compatibility
  runtime.py           # Device selection, seeds, optimizer parameter groups
  train.py             # Training and resume command
  evaluate.py          # Validation/test evaluation command
  predict.py           # Single-image mask prediction command
  visualization.py     # Prediction figures and loss curves
  audit.py             # Native-annotation audit command
notebooks/
  exploration.ipynb    # Original self-contained learning walkthrough and outputs
results/
  metrics.json         # Recorded test comparison
  annotation_audit.json
  validation/          # Original validation histories
  figures/             # Selected comparisons, failures, and curves
tests/                # Synthetic tests; no dataset or weights required
```

`data/`, `outputs/`, model weights, environments, and caches are ignored by Git.
The existing dataset and checkpoints stay in their original local paths. No
pretrained segmentation checkpoints are distributed in this repository.

## Installation

Use **Python 3.12**. From the project root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
pet-segmentation --help
```

Alternatively, with Poetry:

```sh
poetry install
poetry run pet-segmentation --help
```

`poetry.lock` records the experiment environment. Editable pip installation follows
the compatible ranges in `pyproject.toml`; use Poetry for the locked dependencies.
Automatic device selection tries CUDA, then MPS, then CPU. Use `--device cpu`,
`--device mps`, or `--device cuda` to select explicitly. The recorded runs used MPS.

The examples below assume the project root is the working directory. Package
commands also accept explicit paths and do not depend on notebook state.

## Train

Start each new run in an empty directory:

```sh
pet-segmentation train --model scratch --epochs 3 \
  --data-dir data --output-dir outputs/scratch-run --download

pet-segmentation train --model resnet18 --epochs 3 \
  --data-dir data --output-dir outputs/resnet18-run
```

`--download` permits downloading the Oxford dataset. New ResNet18 runs additionally
load/download ImageNet encoder weights (about 45 MB) into the run's torch cache.
Resuming a model or running inference does not download pretrained weights.

Each completed epoch writes `epoch_XXX.pt`, `history.json`, `best.json`, and
`config.json`. `best.json` identifies the checkpoint with highest validation mIoU;
check the selected filename rather than automatically using the last epoch.
Existing checkpoint files are never overwritten by the training command.

To resume after an interruption at epoch 2:

```sh
pet-segmentation train --model scratch --epochs 3 \
  --resume outputs/scratch-run/epoch_002.pt --output-dir outputs/scratch-run
```

`--epochs` is the **total completed-epoch target**, not the number of extra epochs.
Model, optimizer, split indices, history, and available random-generator states are
restored. Saved optimizer settings take precedence over learning-rate flags on resume.
New runs seed initialization and shuffle order as well as the split. Exact equality
across hardware/backends is not guaranteed. Legacy notebook checkpoints do not
contain all the random-generator state saved by new package runs.

To continue an original local notebook checkpoint in a separate run directory:

```sh
pet-segmentation train --model scratch --epochs 3 \
  --resume outputs/baseline_epoch_02.pt --output-dir outputs/scratch-resumed
```

## Evaluate

These commands use the original local validation-selected checkpoints. In a fresh
clone, train first and substitute the selected checkpoint from your run's `best.json`.

```sh
pet-segmentation evaluate --checkpoint outputs/baseline_epoch_02.pt \
  --split test --output outputs/scratch-test.json

pet-segmentation evaluate --checkpoint outputs/resnet18_unet/resnet18_unet_epoch_03.pt \
  --split test --per-image --output outputs/resnet18-test.json
```

Use `--split val` for the exact saved validation indices. Architecture and input
size are recovered from the checkpoint. Evaluation uses no optimizer or gradient
updates, includes all examples, and weights loss correctly for an incomplete final
batch. `--per-image` adds image IDs and individual macro IoUs for failure inspection.
The reported dataset mIoU is always computed from accumulated counts.

## Predict an image

```sh
pet-segmentation predict \
  --checkpoint outputs/resnet18_unet/resnet18_unet_epoch_03.pt \
  --image data/oxford-iiit-pet/images/Abyssinian_201.jpg \
  --output-dir outputs/prediction
```

Outputs are `prediction.png` (integer labels **0/1/2**), `prediction_color.png`, and
`preview.png`. Prediction masks have the checkpoint's resized resolution, normally
256 × 256; they are not automatically restored to native image size. Optionally
provide `--target path/to/original_trimap.png` for a ground-truth comparison.

## Annotation audit and limitations

```sh
pet-segmentation audit --data-dir data --split test --output outputs/annotation-audit.json
```

The audit found **seven original test masks containing only background despite
visible pets**. The errors precede resizing and label remapping. They are recorded
in [results/annotation_audit.json](results/annotation_audit.json).

![Example of a missing foreground annotation](results/figures/annotation_error.png)

All seven remain in the full-test scores. They were excluded only from the visual
failure shortlist. A missing-foreground check cannot detect all incorrect or
ambiguous nonempty annotations, so visual review remains necessary.

A genuine model limitation appears in `Persian_85`: the pretrained model includes
much of the fluffy background in the cat prediction. Similar fur/background
appearance is a plausible contributor. The scratch model's central region happens
to overlap the annotated cat more closely in this example.

![Texture-related failure with a nonempty annotation](results/figures/texture_failure.png)

Softmax probabilities are not calibrated correctness guarantees. Disagreement with
an incorrect label also must not be interpreted as a proven visual mistake.
Other limitations include the short training budget, square image resizing, one
split/run per approach, and an uncertain boundary class treated as a hard target.

The original scratch epoch-1 checkpoint was overwritten during notebook exploration;
epochs 2 and 3 and their embedded original history are retained. The tracked validation
history is that original three-epoch run, not the later isolated epoch-1 rerun.

## Learning notebook and verification

The notebook remains self-contained to preserve the step-by-step derivations. It is
not the package's execution entry point. **Do not use Run All just to inspect results**:
the early scratch-training cell trains, and later cells restore saved models. Existing
outputs can be read without re-executing training. A fresh clone needs local data and
trained checkpoints before executing the checkpoint-dependent notebook cells.

Run the focused CPU tests after installation:

```sh
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

Tests cover preprocessing, split integrity, exact metric counts, uneven batches,
notebook/model parity, optimizer groups, checkpoint compatibility, resume behavior,
and prediction outputs. They use synthetic examples; no Oxford download, ImageNet
weights, or full-model training is required. GitHub Actions runs these checks on CPU.

## References and attribution

- Parkhi et al., [Cats and Dogs / Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), CVPR 2012.
- Ronneberger et al., [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597), 2015.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), 2015.
- [Torchvision ResNet18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

Example figures derive from Oxford-IIIT Pet images and annotations. The dataset
page specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
image copyright remains with the original owners.

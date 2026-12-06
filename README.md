# PadMTL

**Oil and Gas Site Mapping from RGB–NIR Aerial Imagery: The PadMTL Dataset and Multi-Task Learning Framework**

PadMTL jointly predicts oil and gas site presence, pad masks, and wellhead boxes from four-channel aerial tiles.

## Architecture

- MAE ViT-B/16 shared encoder, with features from blocks 3, 6, 9, and 12.
- Residual task adapters for classification, segmentation, and detection.
- Global average pooling and a linear classification head.
- A segmentation decoder with lateral projections, pyramid pooling, and top-down fusion.
- A convolution and window-attention detail encoder, fusion pyramid, and Faster R-CNN detection head.
- Joint objective: `0.2 * classification + 0.3 * segmentation + 0.5 * detection`.
- Segmentation supervision: class-weighted cross-entropy, region mutual information, and auxiliary cross-entropy with weight 0.4. Background and pad class weights are 1 and 2.

## Dataset

The PadMTL Dataset contains 256×256-pixel NAIP aerial tiles at approximately 1 m ground sampling distance. The channel order is red, green, blue, and near-infrared. Positive sites are primarily located in the Permian Basin, Texas and New Mexico. Negative tiles come from protected areas screened using oil and gas infrastructure spatial exclusion. Splits are grouped by source scene.

| Split | Positive | Negative | Tiles | Wellhead boxes |
|---|---:|---:|---:|---:|
| Train | 1,993 | 14,075 | 16,068 | 1,674 |
| Validation | 254 | 1,759 | 2,013 | 195 |
| Test | 261 | 1,759 | 2,020 | 177 |
| Total | 2,508 | 17,593 | 20,101 | 2,046 |

[Dataset repository](https://huggingface.co/datasets/ZJYUESTC/PadMTL) · [Data format](docs/DATASET.md)

[Model weights](https://huggingface.co/ZJYUESTC/PadMTL_Weight)

## Installation

Training uses Linux and CUDA. The reference dependencies are PyTorch 2.9.1, torchvision 0.24.1, and timm 1.0.22. Python 3.11 is recommended. Install matching PyTorch and torchvision wheels for your platform, then install the project:

```bash
python -m venv /mnt/padmtl_env
source /mnt/padmtl_env/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## Training and Evaluation

Set the runtime root in `configs/suite.json`; its default is `/mnt/padmtl`. Data, weights, caches, logs, and outputs are stored under this root.

```bash
python scripts/download_pretrained.py
python scripts/audit_data.py --config configs/suite.json
python scripts/run_queue.py --runs M00_full
python scripts/run_queue.py --runs M00_full --gpus 0 --execute
```

The queue runs a short training check, trains the model, and evaluates the validation-selected best checkpoint on the test set. It supports process locks, completion markers, and checkpoint resume. After successful training and testing, it retains `best.pth` and removes `last.pth`.

For background execution:

```bash
bash scripts/launch_nohup.sh
```

`M00_full` is the complete model. The suite includes component ablations, an input-channel control, and three single-task controls. Run all configurations on two GPUs:

```bash
python scripts/run_queue.py --include-optional --gpus 0,1 --execute
```

Each GPU executes its assigned runs sequentially. Defaults: up to 120,000 updates, validation every 1,000 updates, early stopping with patience 20 after 40,000 updates, effective batch size 8, micro-batch size 4, encoder learning rate `1e-5`, task-module learning rate `1e-4`, and AdamW weight decay 0.05. Checkpoint selection averages validation metrics for the supervised tasks.

Outputs are stored in `/mnt/padmtl/outputs/padmtl/<run>/`, including checkpoints, validation history, per-tile predictions, test metrics, and protocol hashes.

## Inference and Gradient Diagnostics

```bash
python scripts/infer.py \
  --checkpoint /mnt/padmtl/outputs/padmtl/M00_full/best.pth \
  --image /mnt/padmtl/example.png \
  --output /mnt/padmtl/predictions/example
python scripts/runner.py probe --run M00_full --probe-batches 8
python scripts/collect.py
```

Inference returns the site probability, pad mask, and wellhead boxes. Each task retains its output independently. Detection uses non-maximum suppression and COCO evaluation.

## Recorded Test Results

The archived `M00_full` results are available in [the metrics JSON](results/reported_metrics.json).

| Classification F1 (%) | Pad foreground IoU (%) | Wellhead AP50 (%) | Wellhead AP50:95 (%) |
|---:|---:|---:|---:|
| 99.42 | 85.76 | 83.49 | 46.01 |

## Verification

Server source comparisons were completed on December 6, 2026. Component comparisons and source hashes are recorded in [source provenance](docs/source_provenance.json).

```bash
python -m unittest discover -s tests -v
```

CPU tests cover three-task forward and backward passes, encoder gradients, detection inference, near-infrared initialization, RMI gradients, negative-label integrity, scene separation, and validation selection. The queue runs a short check on the target GPU before training.

See [implementation sources](docs/THIRD_PARTY.md) for dependencies and citations.

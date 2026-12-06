# PadMTL Dataset

## Labels

- Site classification: 0 for negative tiles; 1 for oil and gas site tiles.
- Pad segmentation: 0 for background; 1 for pad. The loader also reads foreground value 255.
- Wellhead detection: category 1 for wellheads; category 0 is detector background.
- Negative tiles have all-background masks and empty box lists.

Images are uint8 PNGs with shape 256×256×4. Channels are red, green, blue, and near-infrared. Preserve all four channels when reading the PNG; the fourth channel stores near-infrared measurements.

## Files

The split manifests are `train.json`, `val.json`, and `test.json`. Each record contains:

```json
{
  "id": "example_tile",
  "group": "example_source_scene",
  "class_label": 1,
  "image": "train/images/example_tile.png",
  "mask": "train/masks/example_tile.png",
  "boxes": "train/boxes/example_tile.json"
}
```

Box coordinates are in pixels, measured from the top-left corner. Each box JSON contains a list of rectangles:

```json
[{"label": "wellhead", "points": [[80.0, 80.0], [93.0, 94.0]]}]
```

Download all shards and extract them into `/mnt/padmtl/data/processed/wh_only_v1`. Place the three split manifests in the same directory. Resolve their relative paths and audit the dataset:

```bash
python scripts/prepare_manifests.py --dataset /mnt/padmtl/data/processed/wh_only_v1
python scripts/audit_data.py
```

Relative manifests are backed up under `manifests_relative/`. Tile identifiers, labels, and split membership remain fixed.

## Preprocessing and Evaluation

Divide image values by 255 and normalize using `configs/normalization.json`. These statistics were fitted on 512 training images.

Classification uses threshold 0.5. Segmentation uses pixel-wise argmax. Detection uses COCO 101-point interpolated average precision with at most 100 predictions per image. Aggregate pad IoU uses the accumulated pixel confusion matrix. Positive-tile IoU is reported separately.

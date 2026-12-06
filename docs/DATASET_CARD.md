---
task_categories:
- image-classification
- image-segmentation
- object-detection
tags:
- remote-sensing
- aerial-imagery
- oil-and-gas
- multispectral
size_categories:
- 10K<n<100K
---
# PadMTL Dataset

The PadMTL Dataset supports oil and gas site classification, pad segmentation, and wellhead detection from RGB–NIR aerial imagery.

## Data

The dataset contains 20,101 NAIP image tiles with 2,508 positive and 17,593 negative tiles. Each uint8 PNG has four channels in red, green, blue, and near-infrared order, a size of 256×256 pixels, and approximately 1 m ground sampling distance. Positive sites are primarily located in the Permian Basin, Texas and New Mexico. Negative tiles are sampled from protected areas screened with oil and gas infrastructure spatial exclusion.

| Split | Positive | Negative | Tiles | Wellhead boxes |
|---|---:|---:|---:|---:|
| Train | 1,993 | 14,075 | 16,068 | 1,674 |
| Validation | 254 | 1,759 | 2,013 | 195 |
| Test | 261 | 1,759 | 2,020 | 177 |
| Total | 2,508 | 17,593 | 20,101 | 2,046 |

Splits are grouped by source scene. Classification labels are 0 for negative and 1 for positive tiles. Segmentation labels are 0 for background and 1 for pad. Box files contain rectangles with the label `wellhead`. Negative tiles have all-background masks and empty box lists.

## Download and Prepare

```bash
hf download ZJYUESTC/PadMTL --repo-type dataset --local-dir /mnt/padmtl_download
mkdir -p /mnt/padmtl/data/processed/wh_only_v1
for shard in /mnt/padmtl_download/data/*.tar.gz; do
  tar -xzf "$shard" -C /mnt/padmtl/data/processed/wh_only_v1
done
cp /mnt/padmtl_download/{train,val,test}.json /mnt/padmtl/data/processed/wh_only_v1/
```

In the [PadMTL code repository](https://github.com/ZJYUESTC/PadMTL), resolve the manifest paths and run the data audit:

```bash
python scripts/prepare_manifests.py --dataset /mnt/padmtl/data/processed/wh_only_v1
python scripts/audit_data.py
```

Each manifest record provides the tile identifier, source-scene group, class label, image path, mask path, and box path. `checksums.json` records SHA-256 checksums for the archive shards. `dataset_info.json` provides channel definitions and split counts.

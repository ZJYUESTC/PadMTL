---
library_name: pytorch
pipeline_tag: object-detection
tags:
- remote-sensing
- multi-task-learning
- aerial-imagery
- semantic-segmentation
---
# PadMTL Weights

PadMTL maps oil and gas sites from 256×256 RGB–NIR aerial tiles. It jointly predicts site presence, pad masks, and wellhead boxes.

## Model

The network combines a MAE ViT-B/16 shared encoder, residual task adapters, a multiscale segmentation decoder, and a convolution/window-attention detail encoder with a Faster R-CNN detection head. The checkpoint is the validation-selected `M00_full` model.

| Classification F1 (%) | Pad foreground IoU (%) | Wellhead AP50 (%) | Wellhead AP50:95 (%) |
|---:|---:|---:|---:|
| 99.42 | 85.76 | 83.49 | 46.01 |

Evaluation uses 2,020 test tiles: 261 positive and 1,759 negative tiles, with 177 annotated wellhead boxes.

## Files

- `model.safetensors`: model parameters.
- `config.json`: architecture and task configuration.
- `normalization.json`: RGB–NIR channel statistics.
- `test_metrics.json`: recorded test metrics.
- `tensor_shapes.json`: parameter names, shapes, and dtypes.
- `checksums.json`: model SHA-256 checksum.

## Loading

Install the [PadMTL code](https://github.com/ZJYUESTC/PadMTL), then load the parameters:

```python
import json
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from padmtl.model import Model

repo = "ZJYUESTC/PadMTL_Weight"
norm_path = hf_hub_download(repo, "normalization.json")
weights_path = hf_hub_download(repo, "model.safetensors")
with open(norm_path) as f:
    norm = json.load(f)
model = Model(norm["mean"], norm["std"], pretrained=False)
model.load_state_dict(load_file(weights_path), strict=True)
model.eval()
```

Input tensors have shape `[4, 256, 256]`, use RGB–NIR channel order, and contain values in `[0, 1]`. The model applies channel normalization internally.

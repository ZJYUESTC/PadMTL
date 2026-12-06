# Implementation Sources

- MAE: He et al., *Masked Autoencoders Are Scalable Vision Learners*, CVPR 2022. [Official repository](https://github.com/facebookresearch/mae). The download script retrieves the official pretrained encoder.
- Vision Transformer: [timm](https://github.com/huggingface/pytorch-image-models).
- Faster R-CNN, RoIAlign, window attention, and non-maximum suppression: [torchvision](https://github.com/pytorch/vision).
- Region mutual information: Zhao et al., *Region Mutual Information Loss for Semantic Segmentation*, NeurIPS 2019. [Official implementation](https://github.com/ZJULearning/RMI). `padmtl/rmi_loss.py` contains the project's regional term with current PyTorch linear algebra APIs.
- COCO evaluation: [COCO API](https://github.com/cocodataset/cocoapi).

Third-party code and model weights follow their respective licenses.

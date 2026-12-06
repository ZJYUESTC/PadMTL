# -*- coding: utf-8 -*-
"""RMI 区域互信息损失（仅区域项）。

来源：ZJULearning/RMI（官方实现，NeurIPS 2019）
  - losses/rmi/rmi.py  : RMILoss.rmi_lower_bound / forward_sigmoid
  - losses/rmi/rmi_utils.py : map_get_pairs / log_det_by_cholesky
本文件只做三处改动，其余数学与常数逐字保留：
  1) 只导出**区域项**（官方 forward_sigmoid 里已含 BCE，方案要求不得与我们的 CE 重复相加）；
  2) torch.cholesky → torch.linalg.cholesky（新版 PyTorch 兼容）；
  3) torch.cuda.DoubleTensor → .double()。
num_classes 改为 2（背景/场坪）。

权重约定：官方 lambda_way=1、loss_weight_lambda=0.5 时
    final = 0.5*BCE + 0.5*RMI   → CE:RMI = 1:1
我们外部 CE 权重固定 1.0（B0 协议不变），因此把 RMI 系数设 1.0 以保持同一比例。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EULER = 2.718281828
_PI = 3.14159265
_LN_2_PI = 1.837877
_CLIP_MIN = 1e-6
_CLIP_MAX = 1.0
_POS_ALPHA = 5e-4
_IS_SUM = 1


def map_get_pairs(labels_4D, probs_4D, radius=3, is_combine=True):
    """官方 rmi_utils.map_get_pairs，逐字保留。"""
    label_shape = labels_4D.size()
    h, w = label_shape[2], label_shape[3]
    new_h, new_w = h - (radius - 1), w - (radius - 1)
    la_ns, pr_ns = [], []
    for y in range(0, radius, 1):
        for x in range(0, radius, 1):
            la_ns.append(labels_4D[:, :, y:y + new_h, x:x + new_w])
            pr_ns.append(probs_4D[:, :, y:y + new_h, x:x + new_w])
    if is_combine:
        return torch.stack(la_ns + pr_ns, dim=2)
    return torch.stack(la_ns, dim=2), torch.stack(pr_ns, dim=2)


def log_det_by_cholesky(matrix):
    """官方实现，仅把 torch.cholesky 换成 torch.linalg.cholesky。"""
    chol = torch.linalg.cholesky(matrix)
    return 2.0 * torch.sum(torch.log(torch.diagonal(chol, dim1=-2, dim2=-1) + 1e-8), dim=-1)


class RMIRegion(nn.Module):
    """只计算区域互信息下界项（不含 CE/BCE）。"""

    def __init__(self, num_classes=2, rmi_radius=3, rmi_pool_way=0,
                 rmi_pool_size=3, rmi_pool_stride=3):
        super().__init__()
        assert rmi_radius in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert rmi_pool_way in [0, 1, 2, 3]
        assert rmi_pool_size == rmi_pool_stride
        self.num_classes = num_classes
        self.rmi_radius = rmi_radius
        self.rmi_pool_way = rmi_pool_way
        self.rmi_pool_size = rmi_pool_size
        self.rmi_pool_stride = rmi_pool_stride
        self.half_d = self.rmi_radius * self.rmi_radius
        self.d = 2 * self.half_d
        self.kernel_padding = self.rmi_pool_size // 2
        self.ignore_index = 255

    def forward(self, logits_4D, labels_4D):
        """logits [N,C,H,W] float, labels [N,H,W] long → 区域项标量。"""
        label_mask_3D = labels_4D < self.num_classes
        valid_onehot = F.one_hot(labels_4D.long() * label_mask_3D.long(),
                                 num_classes=self.num_classes).float()
        label_mask_3D = label_mask_3D.float()
        valid_onehot = valid_onehot * label_mask_3D.unsqueeze(dim=3)
        valid_onehot.requires_grad_(False)
        probs_4D = logits_4D.sigmoid() * label_mask_3D.unsqueeze(dim=1) + _CLIP_MIN
        valid_onehot = valid_onehot.permute(0, 3, 1, 2).requires_grad_(False)
        return self.rmi_lower_bound(valid_onehot, probs_4D)

    def rmi_lower_bound(self, labels_4D, probs_4D):
        assert labels_4D.size() == probs_4D.size()
        p, s = self.rmi_pool_size, self.rmi_pool_stride
        if self.rmi_pool_stride > 1:
            if self.rmi_pool_way == 0:
                labels_4D = F.max_pool2d(labels_4D, kernel_size=p, stride=s, padding=self.kernel_padding)
                probs_4D = F.max_pool2d(probs_4D, kernel_size=p, stride=s, padding=self.kernel_padding)
            elif self.rmi_pool_way == 1:
                labels_4D = F.avg_pool2d(labels_4D, kernel_size=p, stride=s, padding=self.kernel_padding)
                probs_4D = F.avg_pool2d(probs_4D, kernel_size=p, stride=s, padding=self.kernel_padding)
            elif self.rmi_pool_way == 2:
                shape = labels_4D.size()
                new_h, new_w = shape[2] // s, shape[3] // s
                labels_4D = F.interpolate(labels_4D, size=(new_h, new_w), mode="nearest")
                probs_4D = F.interpolate(probs_4D, size=(new_h, new_w), mode="bilinear",
                                         align_corners=True)
            else:
                raise NotImplementedError("Pool way of RMI is not defined")
        label_shape = labels_4D.size()
        n, c = label_shape[0], label_shape[1]
        la_vectors, pr_vectors = map_get_pairs(labels_4D, probs_4D,
                                               radius=self.rmi_radius, is_combine=0)
        la_vectors = la_vectors.view([n, c, self.half_d, -1]).double().requires_grad_(False)
        pr_vectors = pr_vectors.view([n, c, self.half_d, -1]).double()
        diag_matrix = torch.eye(self.half_d, device=pr_vectors.device).unsqueeze(0).unsqueeze(0)
        la_vectors = la_vectors - la_vectors.mean(dim=3, keepdim=True)
        la_cov = torch.matmul(la_vectors, la_vectors.transpose(2, 3))
        pr_vectors = pr_vectors - pr_vectors.mean(dim=3, keepdim=True)
        pr_cov = torch.matmul(pr_vectors, pr_vectors.transpose(2, 3))
        pr_cov_inv = torch.inverse(pr_cov + diag_matrix * _POS_ALPHA)
        la_pr_cov = torch.matmul(la_vectors, pr_vectors.transpose(2, 3))
        appro_var = la_cov - torch.matmul(la_pr_cov.matmul(pr_cov_inv),
                                          la_pr_cov.transpose(-2, -1))
        rmi_now = 0.5 * log_det_by_cholesky(appro_var + diag_matrix * _POS_ALPHA)
        rmi_per_class = rmi_now.view([-1, self.num_classes]).mean(dim=0).float()
        rmi_per_class = torch.div(rmi_per_class, float(self.half_d))
        return torch.sum(rmi_per_class) if _IS_SUM else torch.mean(rmi_per_class)

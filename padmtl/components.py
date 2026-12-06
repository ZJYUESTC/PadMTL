"""Task adapters and fusion pyramid extracted from the archived project implementation."""
import os
import torch
from torch import nn
from torch.nn import functional as F

class FusionPyramid(nn.Module):
    """Scale-correct pyramid over RoMA's four multi-depth outputs.

    Verified by probe: for a 256 px input the backbone returns four tensors at
    strides 4/8/16/32 (64/32/16/8 cells). They are *different scales*, not four
    views of one scale, so they are combined through a standard top-down FPN path
    (1x1 lateral per level, nearest-neighbour top-down merge, 3x3 output) instead of
    being concatenated.

    When `use_detail` is set, a CNN branch supplies genuine stride-4/stride-8
    features that a patch-16 backbone cannot produce; they enter as zero-initialised
    residuals so a freshly initialised model starts identical to the RoMA-only one.
    """

    def __init__(self, in_channels=768, out_channels=256, use_detail=False,
                 detail_channels=(64, 128), detail_init=0.0,
                 lateral_channels=(128, 256, 384, 768)):
        super().__init__()
        self.use_detail = use_detail
        # channel budget grows as spatial resolution shrinks:
        # (stride4, stride8, stride16, stride32) = (128, 256, 384, 768).
        self.lateral_channels = tuple(lateral_channels)
        self.laterals = nn.ModuleList([
            nn.Conv2d(in_channels, c, 1) for c in self.lateral_channels])
        # top-down merges need a projection because the top-down source has a wider
        # channel budget than the level it is added into.
        self.topdown = nn.ModuleList([
            nn.Conv2d(self.lateral_channels[i + 1], self.lateral_channels[i], 1)
            for i in range(3)])
        self.outputs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 3, padding=1, bias=False),
                nn.GroupNorm(32, out_channels), nn.GELU())
            for c in self.lateral_channels])
        if use_detail:
            self.lat4 = nn.Conv2d(detail_channels[0], self.lateral_channels[0], 1)
            self.lat8 = nn.Conv2d(detail_channels[1], self.lateral_channels[1], 1)
            self.detail_gamma = nn.Parameter(torch.tensor(float(detail_init)))
        self.strides = (4, 8, 16, 32)

    def forward(self, depths, detail=None):
        if len(depths) != 4:
            raise ValueError(f"FusionPyramid expects four depths, got {len(depths)}")
        l2, l3, l4, l5 = [layer(x) for layer, x in zip(self.laterals, depths)]
        if os.environ.get("ROMA_V3_DEBUG"):
            print(f"[dbg] lateral shapes l2={tuple(l2.shape)} l3={tuple(l3.shape)} "
                  f"l4={tuple(l4.shape)} l5={tuple(l5.shape)}", flush=True)
        # top-down pathway, deepest first, with the projection that makes the channel
        # counts line up at each merge
        l4 = l4 + F.interpolate(self.topdown[2](l5), size=l4.shape[-2:], mode="nearest")
        l3 = l3 + F.interpolate(self.topdown[1](l4), size=l3.shape[-2:], mode="nearest")
        l2 = l2 + F.interpolate(self.topdown[0](l3), size=l2.shape[-2:], mode="nearest")
        if self.use_detail and detail is not None:
            c4, c8 = detail
            l2 = l2 + self.detail_gamma * self.lat4(c4)
            l3 = l3 + self.detail_gamma * self.lat8(c8)
        return tuple(layer(x) for layer, x in zip(self.outputs, (l2, l3, l4, l5)))

class ResidualAdapter(nn.Module):
    """Simple task adapter: 1x1 down, 3x3 depthwise, 1x1 up, zero-initialised residual."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.body = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(min(32, hidden), hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(min(32, hidden), hidden), nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False))
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gamma * self.body(x)

class TaskAdapters(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cls = ResidualAdapter(channels)
        self.seg = ResidualAdapter(channels)
        self.det = ResidualAdapter(channels)

    def forward(self, x, task):
        return getattr(self, task)(x)

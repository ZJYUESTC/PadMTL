"""MAE ViT-B/16 encoder; intermediate block outputs and RGB-mean NIR inflation."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_LAYERS = (2, 5, 8, 11)      # 取第 3/6/9/12 个 block
SIDE_DINO = 252                 # 14*18
SIDE_16 = 256                   # 16*16
TARGET = 16


def _hub_dir():
    return os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub")


def _inflate(conv, in_chans=4):
    if conv.in_channels == in_chans:
        return conv
    new = nn.Conv2d(in_chans, conv.out_channels, conv.kernel_size,
                    conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv.weight[:, :3]
        new.weight[:, 3] = conv.weight[:, :3].mean(1)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def _interp_pos(pos, n_target):
    """pos: [1, 1+N, D] 或 [1, N, D] → 插值到 n_target 个 token。"""
    cls = None
    if pos.shape[1] in (n_target, n_target + 1):
        return pos
    if pos.shape[1] >= 1 and int(round((pos.shape[1] - 1) ** 0.5)) ** 2 == pos.shape[1] - 1:
        cls, grid = pos[:, :1], pos[:, 1:]
    else:
        cls, grid = None, pos
    n = grid.shape[1]
    h = w = int(round(n ** 0.5))
    th = tw = int(round(n_target ** 0.5))
    g = grid.reshape(1, h, w, -1).permute(0, 3, 1, 2)
    g = F.interpolate(g, size=(th, tw), mode="bicubic", align_corners=False)
    g = g.permute(0, 2, 3, 1).reshape(1, th * tw, -1)
    return torch.cat([cls, g], 1) if cls is not None else g


class SSLEncoder(nn.Module):
    """通用 ViT 槽位实现：block 2/5/8/11 的输出 reshape 成 16×16。"""

    def __init__(self, kind, pretrained=True):
        super().__init__()
        self.kind = kind
        if kind != "mae_b16":
            raise ValueError("The final PadMTL model uses mae_b16")
        import timm
        self.net = timm.create_model("vit_base_patch16_224", pretrained=False,
                                     num_classes=0, img_size=SIDE_16)
        self.side = SIDE_16
        self.dim = 768

        self.proj = None
        if self.dim != 768:
            self.proj = nn.Conv2d(self.dim, 768, 1)      # 1024 → 768 对齐契约

        if kind in ("mae_b16", "clip_b16"):
            if pretrained:
                self._load_pretrained()                  # 先按 3 通道载入预训练权重
            self.net.patch_embed.proj = _inflate(self.net.patch_embed.proj)   # 再扩成 4 通道

    # ---------- 载入自监督权重 ----------
    def _load_pretrained(self):
        ck_dir = os.path.dirname(os.environ["PADMTL_MAE_WEIGHTS"])
        own = self.net.state_dict()
        if self.kind == "mae_b16":
            sd = torch.load(os.environ["PADMTL_MAE_WEIGHTS"],
                            map_location="cpu", weights_only=False)
            sd = sd["model"] if "model" in sd else sd
            if "pos_embed" in sd:
                sd["pos_embed"] = _interp_pos(sd["pos_embed"], 256)
            keep, drop = {}, []
            for k, v in sd.items():
                if k in own and hasattr(v, "shape") and tuple(v.shape) == tuple(own[k].shape):
                    keep[k] = v
                elif k in own:
                    drop.append((k, tuple(v.shape), tuple(own[k].shape)))
            expected = {k for k in own if not k.startswith("head.")}
            missing = sorted(expected - keep.keys())
            if missing:
                raise ValueError(f"Incomplete MAE encoder checkpoint: {missing[:10]}")
            self.net.load_state_dict(keep, strict=False)
            print("  [MAE] 载入 %d 个张量，跳过 %d 个形状不符" % (len(keep), len(drop)), flush=True)
    # ---------- 前向 ----------
    def forward(self, x):
        if x.shape[-1] != self.side:
            x = F.interpolate(x, size=(self.side, self.side), mode="bilinear",
                              align_corners=False)
        if self.kind == "mae_b16" or self.kind == "clip_b16":
            t = self.net.patch_embed(x)
            t = self.net._pos_embed(t) if hasattr(self.net, "_pos_embed") else t
            t = self.net.patch_drop(t)
            t = self.net.norm_pre(t)
            feats = []
            for i, blk in enumerate(self.net.blocks):
                t = blk(t)
                if i in OUT_LAYERS:
                    feats.append(t)
            B = x.shape[0]
            out = []
            for fm in feats:
                n_tok = fm.shape[1]
                h = int(round(n_tok ** 0.5))
                if h * h != n_tok:                       # 含 cls token，切掉
                    fm = fm[:, 1:, :]
                    h = int(round((n_tok - 1) ** 0.5))
                z = fm.transpose(1, 2).reshape(B, -1, h, h)
                z = F.interpolate(z, size=(TARGET, TARGET), mode="bilinear",
                                  align_corners=False)
                out.append(self.proj(z) if self.proj is not None else z)
            return out

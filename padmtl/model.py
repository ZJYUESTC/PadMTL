"""Final PadMTL model, with no mmcv/mmseg/Mamba dependency."""
import collections
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.swin_transformer import SwinTransformerBlock
from padmtl.encoder import SSLEncoder
from padmtl.components import FusionPyramid, TaskAdapters
from padmtl.data import Data, collate, to_cuda

def conv(a,b,stride=1):return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(min(32,b),b),nn.GELU())

class Detail(nn.Module):
 def __init__(self):
  super().__init__();self.stem=nn.Sequential(conv(4,32,2),conv(32,32),conv(32,32));self.stage1=nn.Sequential(conv(32,32),conv(32,32))
  self.down1=conv(32,64,2);self.down2=conv(64,128,2)
  self.a4=nn.Sequential(*[SwinTransformerBlock(64,4,[8,8],[0,0] if i==0 else [4,4],stochastic_depth_prob=.1) for i in range(2)])
  self.a8=nn.Sequential(*[SwinTransformerBlock(128,8,[8,8],[0,0] if i==0 else [4,4],stochastic_depth_prob=.1) for i in range(2)])
 def forward(self,x):
  x=self.down1(self.stage1(self.stem(x)));c4=self.a4(x.permute(0,2,3,1)).permute(0,3,1,2)
  c8=self.a8(self.down2(c4).permute(0,2,3,1)).permute(0,3,1,2);return c4,c8

class Backbone(nn.Module):
 def __init__(self,pretrained=True):
  super().__init__();self.encoder=SSLEncoder("mae_b16",pretrained=pretrained);self.detail=Detail();self.adapters=TaskAdapters(768)
  self.neck=FusionPyramid(use_detail=True);self.out_channels=256
  self.scale=nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(768,768,2,2),nn.GroupNorm(32,768),nn.GELU(),nn.ConvTranspose2d(768,768,2,2)),nn.ConvTranspose2d(768,768,2,2),nn.Identity(),nn.MaxPool2d(2,2)])
 def forward(self,x):
  raw=[scale(z) for scale,z in zip(self.scale,self.encoder(x))];self.raw=raw
  det=[self.adapters(z,'det') for z in raw]
  return collections.OrderedDict((str(i),z) for i,z in enumerate(self.neck(det,self.detail(x))))

class Seg(nn.Module):
 def __init__(self):
  super().__init__();self.lateral=nn.ModuleList([nn.Conv2d(768,128,1) for _ in range(4)])
  self.ppm=nn.ModuleList([nn.Sequential(nn.AdaptiveAvgPool2d(n),nn.Conv2d(768,128,1),nn.GELU()) for n in [1,2,3,6]])
  self.deep=nn.Conv2d(768+4*128,128,1);self.fuse=nn.Sequential(conv(512,256),nn.Conv2d(256,2,1));self.aux=nn.Conv2d(768,2,1)
 def forward(self,raw):
  lat=[p(z) for p,z in zip(self.lateral,raw)];deep=raw[-1]
  lat[-1]=self.deep(torch.cat([deep]+[F.interpolate(m(deep),size=deep.shape[-2:],mode='bilinear',align_corners=False) for m in self.ppm],1))
  for i in [2,1,0]:lat[i]=lat[i]+F.interpolate(lat[i+1],size=lat[i].shape[-2:],mode='bilinear',align_corners=False)
  z=self.fuse(torch.cat([F.interpolate(t,size=lat[0].shape[-2:],mode='bilinear',align_corners=False) for t in lat],1))
  return F.interpolate(z,size=(256,256),mode='bilinear',align_corners=False),F.interpolate(self.aux(raw[2]),size=(256,256),mode='bilinear',align_corners=False)

class Model(nn.Module):
 def __init__(self,mean,std,pretrained=True):
  super().__init__();b=Backbone(pretrained=pretrained)
  self.det=FasterRCNN(b,num_classes=2,min_size=256,max_size=256,image_mean=mean,image_std=std,
    rpn_anchor_generator=AnchorGenerator(((4,8,16,32),(8,16,32,64),(16,32,64,128),(32,64,128,256)),((.5,1,2),)*4),
    box_roi_pool=MultiScaleRoIAlign(['0','1','2','3'],7,2),rpn_pre_nms_top_n_train=2000,rpn_post_nms_top_n_train=1000,
    rpn_post_nms_top_n_test=1000,box_detections_per_img=100,box_score_thresh=.001,box_nms_thresh=.5)
  self.seg=Seg();self.cls=nn.Sequential(nn.Dropout(.1),nn.Linear(768,2))
 def forward(self,images,targets=None):
  det=self.det(images,targets);b=self.det.backbone;raw=b.raw
  seg,aux=self.seg([b.adapters(z,'seg') for z in raw]);cls=self.cls(b.adapters(raw[-1],'cls').mean((2,3)))
  return det,cls,seg,aux

"""RGBN manifest loader; binary pad masks, one wellhead category, flip augmentation."""
import os,json,random
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
D=Path(os.environ.get('DS_DIR','/mnt/padmtl/data/processed/wh_only_v1'))
_RAM_CACHE={}
_RAM_ON=os.environ.get('RAM_CACHE','0')=='1'

class Data(Dataset):
 def __init__(self,split,aug=False):self.rows=json.loads((D/(split+'.json')).read_text());self.aug=aug
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i]
  if _RAM_ON:
   if r['image'] not in _RAM_CACHE:
    with Image.open(r['image']) as im:_RAM_CACHE[r['image']]=np.array(im)
    if r['class_label'] and r['mask'] not in _RAM_CACHE:
     with Image.open(r['mask']) as im:_RAM_CACHE[r['mask']]=np.array(im)
   a=_RAM_CACHE[r['image']]
  else:
   with Image.open(r['image']) as im:a=np.array(im)
  assert a.shape==(256,256,4)
  image=torch.from_numpy(a.copy()).permute(2,0,1).float()/255
  mask=np.zeros((256,256),np.uint8)
  boxes=[];labels=[]
  if r['class_label']:
   if _RAM_ON:
    mask=_RAM_CACHE.get(r['mask'])
    if mask is None:
     with Image.open(r['mask']) as im:mask=np.array(im)
   else:
    with Image.open(r['mask']) as im:mask=np.array(im)
   for b in json.loads(Path(r['boxes']).read_text(encoding='utf-8')):
    if b['label'] not in ('井口设施','井口','wellhead','1',1):
     raise ValueError('Final dataset contains an unknown detection class')
    q=np.array(b['points']);x0,y0=q.min(0);x1,y1=q.max(0)
    if x1>x0 and y1>y0:boxes.append([max(0,x0),max(0,y0),min(256,x1),min(256,y1)]);labels.append(1)
  boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4);mask=torch.from_numpy((mask>0).astype(np.int64))
  if self.aug and random.random()<.5:
   image=image.flip(-1);mask=mask.flip(-1)
   if len(boxes):boxes[:,[0,2]]=256-boxes[:,[2,0]]
  if self.aug and random.random()<.5:
   image=image.flip(-2);mask=mask.flip(-2)
   if len(boxes):boxes[:,[1,3]]=256-boxes[:,[3,1]]
  return image,{'boxes':boxes,'labels':torch.tensor(labels,dtype=torch.long),'image_id':torch.tensor(i)},mask,r['class_label']

def collate(batch):return tuple(map(list,zip(*batch)))

def to_cuda(batch):
 im,t,ma,cl=batch;return [x.cuda(non_blocking=True) for x in im],[{k:v.cuda() for k,v in x.items()} for x in t],torch.stack(ma).cuda(),torch.tensor(cl,device='cuda')

"""Predict one uint8 RGBN PNG using a trained PadMTL checkpoint."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--image',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--normalization',default=str(Path(__file__).resolve().parents[1]/'configs/normalization.json'));a=p.parse_args()
    import numpy as np
    import torch
    from PIL import Image
    from padmtl.model import Model
    from common import require_mnt
    out=require_mnt(a.output);out.mkdir(parents=True,exist_ok=True)
    norm=json.loads(Path(a.normalization).read_text());model=Model(norm['mean'],norm['std'],pretrained=False)
    # Only load checkpoints produced by this project or otherwise trusted by the operator.
    if Path(a.checkpoint).suffix=='.safetensors':
        from safetensors.torch import load_file
        state=load_file(a.checkpoint,device='cpu')
    else:
        ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        state=ck['model']
    model.load_state_dict(state,strict=True);model.to(a.device).eval()
    image=np.asarray(Image.open(a.image))
    if image.shape!=(256,256,4) or image.dtype!=np.uint8:raise ValueError('Expected uint8 RGBN, 256x256x4')
    x=torch.from_numpy(image.copy()).permute(2,0,1).float().div(255).to(a.device)
    with torch.inference_mode():det,cls,seg,_=model([x])
    Image.fromarray((seg[0].argmax(0).cpu().numpy()*255).astype(np.uint8)).save(out/'pad_mask.png')
    result=dict(site_probability=float(cls.softmax(1)[0,1]),boxes=det[0]['boxes'].cpu().tolist(),scores=det[0]['scores'].cpu().tolist(),labels=det[0]['labels'].cpu().tolist())
    (out/'prediction.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()

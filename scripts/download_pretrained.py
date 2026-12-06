"""Download the official MAE encoder checkpoint to /mnt, atomically."""
import argparse,hashlib,json,os,urllib.request
from pathlib import Path
from common import require_mnt

URL='https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='/mnt/padmtl/checkpoints/mae_pretrain_vit_base.pth');a=ap.parse_args()
    path=require_mnt(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        print('Already exists:',path);return
    import fcntl
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():return
        temp=path.with_suffix('.download')
        with urllib.request.urlopen(URL,timeout=120) as src,temp.open('wb') as dst:
            while chunk:=src.read(4*1024*1024):dst.write(chunk)
        import torch
        checkpoint=torch.load(temp,map_location='cpu',weights_only=True)
        if 'model' not in checkpoint or 'patch_embed.proj.weight' not in checkpoint['model']:
            raise ValueError('Not an MAE encoder checkpoint')
        os.replace(temp,path)
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix('.source.json').write_text(json.dumps(dict(url=URL,sha256=sha),indent=2))
        print('Downloaded:',path,'SHA256:',sha)
if __name__=='__main__':main()

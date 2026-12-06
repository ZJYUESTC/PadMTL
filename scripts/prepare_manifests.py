"""Resolve published relative paths after extracting all dataset shards."""
import argparse,json
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);a=ap.parse_args()
    root=Path(a.dataset).resolve();backup=root/'manifests_relative';backup.mkdir(exist_ok=True)
    for split in ['train','val','test']:
        p=root/(split+'.json');raw=p.read_text(encoding='utf-8');rows=json.loads(raw)
        if not (backup/p.name).exists():(backup/p.name).write_text(raw,encoding='utf-8')
        for row in rows:
            for key in ['image','mask','boxes']:
                f=Path(row[key]);f=f if f.is_absolute() else root/f
                if not f.is_file():raise FileNotFoundError(f)
                row[key]=str(f)
        temp=p.with_suffix('.tmp');temp.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
        print(split,len(rows))
if __name__=='__main__':main()

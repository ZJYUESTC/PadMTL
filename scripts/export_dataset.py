"""Validate and export the fixed PadMTL splits into portable archive shards."""
import argparse,concurrent.futures,hashlib,io,json,tarfile
from pathlib import Path

def export_job(job):
    import numpy as np
    from PIL import Image
    split,index,rows,dest=job
    target=Path(dest)/'data'/f'{split}-{index:05}.tar.gz'
    tmp=target.with_suffix('.partial');records=[];counts=dict(positive=0,negative=0,boxes=0)
    def add(tar,name,content):
        info=tarfile.TarInfo(name);info.size=len(content);info.mtime=0;info.mode=0o644
        tar.addfile(info,io.BytesIO(content))
    with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
        for row in rows:
            ident=str(row['id'])
            if Path(ident).name!=ident or ident in ('.','..'):raise ValueError('Invalid tile ID')
            content=Path(row['image']).read_bytes()
            image=np.asarray(Image.open(io.BytesIO(content)))
            if image.shape!=(256,256,4) or image.dtype!=np.uint8:raise ValueError(f'Invalid RGBN image: {ident}')
            if row.get('mask') and Path(row['mask']).name != 'VIRTUAL_ZERO':
                mask=np.asarray(Image.open(row['mask']))
            else:
                if row['class_label']:raise ValueError(f'Positive tile has no mask: {ident}')
                mask=np.zeros((256,256),dtype=np.uint8)
            if mask.shape!=(256,256) or not set(np.unique(mask)).issubset({0,1,255}):raise ValueError(f'Invalid mask: {ident}')
            boxes=json.loads(Path(row['boxes']).read_text(encoding='utf-8')) if row.get('boxes') else []
            converted=[]
            for box in boxes:
                if box['label'] not in ('井口设施','井口','wellhead','1',1):raise ValueError(f'Invalid target class: {ident}')
                pts=np.asarray(box['points'],dtype=float)
                if pts.ndim!=2 or pts.shape[1]!=2 or not np.isfinite(pts).all():raise ValueError(f'Invalid coordinates: {ident}')
                lo=pts.min(0);hi=pts.max(0)
                if (lo < -1e-6).any() or (hi>256+1e-6).any() or not (hi>lo).all():raise ValueError(f'Invalid box: {ident}')
                converted.append(dict(label='wellhead',points=[lo.clip(0,256).tolist(),hi.clip(0,256).tolist()]))
            y=int(row['class_label'])
            if y not in (0,1):raise ValueError('Invalid class label')
            if not y and (mask.any() or converted):raise ValueError(f'Negative tile has labels: {ident}')
            if y and not mask.any() and not converted:raise ValueError(f'Positive tile has empty labels: {ident}')
            prefix=f'{split}/';rec=dict(id=ident,group=str(row['group']),class_label=y,image=prefix+'images/'+ident+'.png',mask=prefix+'masks/'+ident+'.png',boxes=prefix+'boxes/'+ident+'.json')
            add(tar,rec['image'],content)
            b=io.BytesIO();Image.fromarray((mask>0).astype(np.uint8)).save(b,format='PNG');add(tar,rec['mask'],b.getvalue())
            add(tar,rec['boxes'],json.dumps(converted,ensure_ascii=True).encode())
            counts['positive' if y else 'negative']+=1;counts['boxes']+=len(converted);records.append(rec)
    tmp.replace(target)
    sha=hashlib.sha256()
    with target.open('rb') as f:
        while b:=f.read(4*1024*1024):sha.update(b)
    return dict(split=split,index=index,records=records,counts=counts,file='data/'+target.name,bytes=target.stat().st_size,sha256=sha.hexdigest())

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--shard-size',type=int,default=512);a=p.parse_args()
    source=Path(a.source);out=Path(a.output);(out/'data').mkdir(parents=True,exist_ok=True)
    if (out/'EXPORT_COMPLETE.json').exists():print('Export already complete');return
    jobs=[];groups={};seen=set()
    for split in ('train','val','test'):
        rows=json.loads((source/(split+'.json')).read_text(encoding='utf-8'));groups[split]={str(r['group']) for r in rows}
        for r in rows:
            if r['id'] in seen:raise ValueError('Duplicate tile ID')
            seen.add(r['id'])
        jobs.extend((split,i//a.shard_size,rows[i:i+a.shard_size],str(out)) for i in range(0,len(rows),a.shard_size))
    for a1,b1 in [('train','val'),('train','test'),('val','test')]:
        if groups[a1]&groups[b1]:raise ValueError('Source scene overlap')
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(export_job,j) for j in jobs]
        for future in concurrent.futures.as_completed(futures):
            result=future.result();results.append(result);print('EXPORTED',result['file'],result['bytes'],flush=True)
    stats={}
    for split in ('train','val','test'):
        parts=sorted([x for x in results if x['split']==split],key=lambda x:x['index']);rows=[r for x in parts for r in x['records']]
        (out/(split+'.json')).write_text(json.dumps(rows,indent=2),encoding='utf-8')
        stats[split]=dict(tiles=len(rows),**{k:sum(x['counts'][k] for x in parts) for k in ['positive','negative','boxes']})
    expected={'train':dict(tiles=16068,positive=1993,negative=14075,boxes=1674),'val':dict(tiles=2013,positive=254,negative=1759,boxes=195),'test':dict(tiles=2020,positive=261,negative=1759,boxes=177)}
    if stats!=expected:raise ValueError(f'Split counts differ: {stats}')
    (out/'dataset_info.json').write_text(json.dumps(dict(name='PadMTL Dataset',channels=['red','green','blue','near_infrared'],shape=[256,256,4],tasks=['site_classification','pad_segmentation','wellhead_detection'],splits=stats),indent=2))
    checks=[{k:x[k] for k in ['file','bytes','sha256']} for x in sorted(results,key=lambda x:x['file'])]
    (out/'checksums.json').write_text(json.dumps(checks,indent=2))
    (out/'EXPORT_COMPLETE.json').write_text(json.dumps(dict(tiles=len(seen),shards=len(results),bytes=sum(x['bytes'] for x in results),splits=stats),indent=2))
    print('EXPORT_COMPLETE',stats,flush=True)
if __name__=='__main__':main()

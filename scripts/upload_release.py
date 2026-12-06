"""Upload prepared dataset shards and model weights from the runtime server."""
import argparse,hashlib,json,os,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='/mnt/oilgas_permian');p.add_argument('--export-pid',type=int);a=p.parse_args()
    root=Path(a.root);dataset=root/'reports/padmtl_hf_dataset';weights=root/'reports/padmtl_hf_weights';weights.mkdir(exist_ok=True)
    os.environ.setdefault('HF_HOME',str(root/'cache/hf_publication'))
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','120')
    from huggingface_hub import HfApi
    api=HfApi();print('Authenticated:',api.whoami()['name'],flush=True)
    import torch
    from safetensors.torch import save_file
    source=root/'outputs/completion_20261124/M00_full'
    target=weights/'model.safetensors'
    if not target.exists():
        checkpoint=torch.load(source/'best.pth',map_location='cpu',weights_only=False)
        state={k:v.detach().cpu().contiguous() for k,v in checkpoint['model'].items()}
        save_file(state,str(target),metadata={'format':'pt','architecture':'PadMTL','encoder':'MAE ViT-B/16'})
        shape_manifest={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in state.items()}
        (weights/'tensor_shapes.json').write_text(json.dumps(shape_manifest,indent=2))
        report=json.loads((source/'test.json').read_text())
        (weights/'test_metrics.json').write_text(json.dumps(dict(metrics=report['metrics'],step=report.get('step')),indent=2))
        (weights/'normalization.json').write_bytes((root/'outputs/pad_relation_v1/b0/seed20260921/normalization.json').read_bytes())
        del checkpoint,state
    sha=hashlib.sha256()
    with target.open('rb') as f:
        while b:=f.read(4*1024*1024):sha.update(b)
    (weights/'checksums.json').write_text(json.dumps({'model.safetensors':sha.hexdigest()},indent=2))
    (weights/'config.json').write_text(json.dumps(dict(architecture='PadMTL',encoder='mae_b16',image_size=256,channels=['red','green','blue','near_infrared'],classification_classes=['background','oil_gas_site'],segmentation_classes=['background','pad'],detection_classes=['background','wellhead'],task_weights=[.2,.3,.5]),indent=2))
    # Repository cards are staged next to this upload script.
    cards=root/'reports/code_handoff_20261206'
    (weights/'README.md').write_bytes((cards/'MODEL_CARD.md').read_bytes())
    api.create_repo(repo_id='ZJYUESTC/PadMTL_Weight',repo_type='model',exist_ok=True)
    api.upload_large_folder(repo_id='ZJYUESTC/PadMTL_Weight',repo_type='model',folder_path=str(weights),num_workers=4,print_report_every=60)
    (cards/'WEIGHT_UPLOAD_COMPLETE.json').write_text(json.dumps(dict(repo='ZJYUESTC/PadMTL_Weight',sha256=sha.hexdigest()),indent=2))
    print('WEIGHT_UPLOAD_COMPLETE',flush=True)
    while not (dataset/'EXPORT_COMPLETE.json').exists():
        if a.export_pid:
            try:os.kill(a.export_pid,0)
            except ProcessLookupError:raise RuntimeError('Dataset export ended before completion')
        time.sleep(10)
    (dataset/'README.md').write_bytes((cards/'DATASET_CARD.md').read_bytes())
    api.create_repo(repo_id='ZJYUESTC/PadMTL',repo_type='dataset',exist_ok=True)
    api.upload_large_folder(repo_id='ZJYUESTC/PadMTL',repo_type='dataset',folder_path=str(dataset),num_workers=8,print_report_every=60,ignore_patterns=['*.partial'])
    files=api.list_repo_files('ZJYUESTC/PadMTL',repo_type='dataset')
    expected=json.loads((dataset/'checksums.json').read_text())
    missing=[x['file'] for x in expected if x['file'] not in files]
    if missing:raise RuntimeError(f'Missing remote shards: {missing}')
    (cards/'DATASET_UPLOAD_COMPLETE.json').write_text(json.dumps(dict(repo='ZJYUESTC/PadMTL',shards=len(expected),tiles=20101),indent=2))
    print('DATASET_UPLOAD_COMPLETE',flush=True)
if __name__=='__main__':main()

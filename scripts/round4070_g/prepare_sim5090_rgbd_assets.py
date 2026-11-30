"""Fetch pinned official vision weights outside the Isaac environment."""
import os
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from datetime import datetime,timezone
from huggingface_hub import HfApi,snapshot_download
from run_sim5090_v1 import ROOT,sha,write


def prepare():
    target=ROOT/'external_inputs/rgbd_models_v1';target.mkdir(exist_ok=True)
    models=[]
    for repo,revision,name in (
        ('IDEA-Research/grounding-dino-tiny','a2bb814dd30d776dcf7e30523b00659f4f141c71','grounding_dino_tiny'),
        ('facebook/sam-vit-base','70c1a07f894ebb5b307fd9eaaee97b9dfc16068f','sam_vit_base')):
        info=HfApi().model_info(repo,revision=revision,files_metadata=True)
        directory=target/name
        snapshot_download(repo_id=repo,revision=revision,local_dir=directory,
            allow_patterns=['*.json','*.txt','model.safetensors'],max_workers=3)
        files={str(p.relative_to(directory)):dict(sha256=sha(p),bytes=p.stat().st_size)
               for p in directory.iterdir() if p.is_file()}
        weights=next(f for f in info.siblings if f.rfilename=='model.safetensors')
        expected=weights.lfs.sha256
        if files['model.safetensors']['sha256']!=expected:raise RuntimeError('Official weight SHA256 mismatch')
        models.append(dict(repo=repo,revision=revision,path=str(directory),source='https://huggingface.co/'+repo,
            files=files,official_weight_sha256=expected,weight_hash_verified=True,license='apache-2.0'))
    overlay=ROOT/'external_inputs/vision_python_overlay_v1'
    manifest=dict(schema='SIM5090_PINNED_RGBD_ASSETS_V1',created_utc=datetime.now(timezone.utc).isoformat(),
        models=models,python_overlay=str(overlay),overlay_purpose='Local TorchAudio2.7.0+cu128 matches existing Torch2.7.0+cu128 for Transformers image processor import. Global Isaac environment untouched.',
        overlay_shared_libraries={str(p.relative_to(overlay)):sha(p) for p in overlay.rglob('*.so')},
        model_execution_verified=False,native_rgbd_closed_loop_verified=False)
    write(target/'MODEL_MANIFEST.json',manifest)
    print('Verified pinned official weights:',[(m['repo'],m['official_weight_sha256']) for m in models],flush=True)
    return manifest


if __name__=='__main__':prepare()

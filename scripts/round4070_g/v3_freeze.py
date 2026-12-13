"""Reverify the original evidence and inventory the complete frozen local baseline."""
import csv, importlib.metadata, os, platform, subprocess, sys, zipfile
from pathlib import Path
from recovery_launcher import ROOT,LIB,BASE,read,write
from sim5090_core_v4_dataset import sha

FROZEN='66b8d298ceb6a04a3114f8f26a7d990421ba2048'

def freeze(dst):
    old=dst.parent
    def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
    assert git('rev-parse','codex/rigid-recovery-4070-v1')==FROZEN
    git('bundle','verify',str(dst/'66b8d29-full.bundle'))
    prev={}
    for line in (old/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        h,f=line.split('  ',1);assert sha(old/f)==h,f
        prev[f]=h
    for fn in ('windows_stance.zip','native_evidence.zip'):
        with zipfile.ZipFile(old/fn) as z:assert z.testzip() is None
    runs=list(csv.DictReader((old/'native_runs.csv').open(encoding='utf-8-sig')))
    assert len(runs)==31
    files=[p for p in BASE.rglob('*') if p.is_file()]
    catalog={str(p.relative_to(ROOT)):sha(p) for p in files}
    src=read(BASE/'inputs/initial_aligned.json')['source_sha256']
    src.update(read(BASE/'s4_v3/native/asset_evidence.json')['layer_hashes'])
    src.update({str(ROOT/LIB):'03dfddb9dd026ef461130372fc1d59bc499deb7ada4314bdc2b793f8d0067fa8',
                os.environ['LTC_CALIBRATION_VERIFIER']:'45ecac9c37d4e350f57bff7aee687a5a0902cac1bac94ab80d592e262b0ce218',
                str(ROOT/'external_inputs/falcon/g1_29dof.onnx'):'8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0'})
    bank=read(BASE/'inputs/bank.json');src[bank['urdf']]=bank['urdf_sha256']
    for p,h in src.items():assert sha(p)==h,(p,sha(p))
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    write(dst/'baseline.json',dict(commit=FROZEN,parent=git('rev-parse',FROZEN+'^'),tree=git('rev-parse',FROZEN+'^{tree}'),
        full_bundle_sha256=sha(dst/'66b8d29-full.bundle'),previous_verified=prev,source_files=src,
        python=sys.version,platform=platform.platform(),packages=versions,worker_python=sys.executable,
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True).strip(),
        solver=read(BASE/'s4_v3/native/solver_parameter_readback.json'),timing=read(BASE/'s4_v3/native/path_timing_contract.json'),
        protocol=read(BASE/'s4_v3/protocol.json'),runs=runs,all_recovery_files=catalog))
    print('Verified',len(runs),'runs,',len(catalog),'files,',len(src),'assets')
if __name__=='__main__':freeze(Path(sys.argv[1]).resolve())

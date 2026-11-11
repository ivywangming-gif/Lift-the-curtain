"""Reuse the existing native geometry apparatus against the actual Linux asset.

The only smoke-worker adaptation is its machine-local asset location. No old
library, prior proof, signature, PAUSE queue or experiment labels are consumed.
"""
import argparse
import fcntl
from pathlib import Path
import shutil
import sys
import threading
import os

from run_sim5090_v1 import ROOT, OUTPUT, sha, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root',type=Path,required=True)
    args = p.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True,exist_ok=False)
    lock = (OUTPUT/'campaign.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source = Path(__file__).with_name('physics_collision_smoke.py')
    old = "asset=ROOT/'assets/generated/g1_29dof_falcon_rubberhand.usd'"
    new = "asset=ROOT/'external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd'"
    code = source.read_text()
    if code.count(old)!=1:
        raise RuntimeError('Expected smoke-worker asset binding changed')
    sources = [Path(__file__),source,*[source.with_name(n) for n in (
        'physics_pvd_extract.py','physics_native_bind.py','g1_audit.py')]]
    (root/'runtime_sources').mkdir()
    for path in sources:
        shutil.copyfile(path,root/'runtime_sources'/path.name)
    write(root/'adaptation.json',dict(scope='NEW_SIM5090_NATIVE_CALIBRATION',
        source_sha256={s.name:sha(s) for s in sources},replacement=dict(old=old,new=new),
        hardware_control=False,old_evidence_modified=False))
    sys.argv = [str(source),'--run-root',str(root),'--headless','--device','cuda:0']
    namespace = dict(__file__=str(source),__name__='sim5090_native_smoke')
    exec(compile(code.replace(old,new),str(source)+':5090_asset_adapter','exec'),namespace)
    # Kit shutdown occasionally stalls after all evidence is durable.
    app = namespace['APP']
    original_close = app.close
    def close():
        timer = threading.Timer(15,lambda:os._exit(0 if (root/'summary.json').exists() else 1))
        timer.daemon = True
        timer.start()
        original_close()
        timer.cancel()
    app.close = close
    namespace['main']()


if __name__=='__main__':
    main()

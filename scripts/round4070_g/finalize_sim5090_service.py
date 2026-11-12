"""Save aggregate results and append-only raw hashes after the real worker exits."""
import os
from pathlib import Path
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT,read,sha,write

HERE = Path(__file__).parent
OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'


def main():
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    stamp = time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
    state_path = max(OUT.glob('recovery400_state_v*.json'),
        key=lambda p:int(p.stem.rsplit('_v',1)[1]))
    snapshot = read(state_path)
    snapshot.update(service_result=os.environ.get('SERVICE_RESULT'),
        process_exit_code=os.environ.get('EXIT_CODE'),process_exit_status=os.environ.get('EXIT_STATUS'),
        finalizer_sha256=sha(__file__),snapshot_utc=stamp)
    write(OUT/f'recovery400_service_exit_{stamp}.json',snapshot)
    failures = []
    for command in ([sys.executable,str(HERE/'summarize_sim5090_probe.py')],
            [sys.executable,str(HERE/'index_sim5090_v2.py'),'--name','raw_evidence_recovery_'+stamp]):
        result = subprocess.run(command,cwd=ROOT,env=env)
        if result.returncode:
            failures.append(dict(command=command,returncode=result.returncode))
    if failures:
        raise RuntimeError('Final evidence operations failed: '+str(failures))


if __name__=='__main__':
    main()

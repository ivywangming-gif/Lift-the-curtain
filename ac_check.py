"""Verify committed bytes locally or compare to freshly fetched git objects."""
import sys,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)
def sha(data):return hashlib.sha256(data).hexdigest()
def path(k):return ROOT/k
manifest='action/SHA256SUMS'
if '--build' in sys.argv:
    files=set(json.loads(path('R2M_ACTION_CONDITIONED_DECISION_CONTRACT_V2.json').read_bytes())['artifacts'])
    files.update(git('diff','--cached','--name-only','73c24c4661569d7713fdcc429ac9a1b490dea25f').decode().splitlines())
    files.update(['training/r2m_dev.pt','registry/POINTGOAL_A2_CALIBRATION_V2_RULE_ONLY.json',
                  'source/v3_pointgoal_drop.py','win_models.py','win_replay.py'])
    files.discard(manifest)
    path(manifest).write_bytes(''.join(sha(path(k).read_bytes())+'  '+k+'\n' for k in sorted(files)).encode())
ref=sys.argv[1] if len(sys.argv)>1 and sys.argv[1]!='--build' else None
def content(k):
    return git('show',ref+':'+k) if ref else path(k).read_bytes()
data=content(manifest)
if data!=path(manifest).read_bytes():raise ValueError('manifest mismatch')
lines=data.decode().splitlines()
for line in lines:
    h,k=line.split('  ',1)
    if sha(content(k))!=h:raise ValueError(k)
print(len(lines),'SHA256 OK',ref or 'local',sha(data))

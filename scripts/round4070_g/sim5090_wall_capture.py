"""Adapt only the existing read-only wall capture's scene-root path."""
import hashlib
from pathlib import Path

from run_sim5090_v1 import sha,write


def capture(stage,expected,root):
    root = Path(root)
    source = Path(__file__).with_name('physics_wall_evidence.py')
    code = source.read_text()
    old,new = '/World/GScene/RigidBarrier','/World/Bimanual/RigidBarrier'
    if code.count(old)!=2:
        raise ValueError('Expected wall capture scene-root binding changed')
    adapted = code.replace(old,new)
    digest = hashlib.sha256(adapted.encode()).hexdigest()
    archive = root/'source_snapshot'/'physics_wall_evidence_bimanual.py'
    if archive.exists():
        raise FileExistsError('Append-only wall capture source')
    archive.parent.mkdir(parents=True,exist_ok=True)
    archive.write_text(adapted)
    namespace = dict(__file__=str(source),__name__='sim5090_wall_query')
    exec(compile(adapted,str(archive),'exec'),namespace)
    namespace['SOURCE_SHA'] = digest
    write(root/'wall_capture_adapter.json',dict(original_source_sha256=sha(source),
        wrapper_sha256=sha(__file__),adapted_source_sha256=digest,old_path=old,new_path=new,
        source_archive=str(archive),scope='Read-only native query path adaptation; no simulation/control/geometry change'))
    result = namespace['capture_wall_evidence'](stage,expected,root)
    if result['status']!='VERIFIED':
        raise RuntimeError('Actual Bimanual static wall not verified: '+result['status'])
    return result

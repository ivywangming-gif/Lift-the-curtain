"""Add native numerical-variant provenance to the unchanged physical outcome gates."""
import argparse
from pathlib import Path
import shutil

import audit_sim5090_paired_run as parent
import audit_sim5090_lateral_outcome_v3 as lateral
from run_sim5090_v1 import read, sha, write
from sim5090_g1_solver_order_v1 import ID, FROZEN


def audit(run):
    from pxr import Usd
    variant = read(run/'solver_order_variant_v1.json')
    wrapper = run/'source_snapshot/sim5090_g1_solver_order_v1.py'
    if (variant['id'] != ID or variant['actual_value'] is not True
            or variant['joint_limits_changed'] or variant['frozen_probe_and_followup_changed']
            or sha(wrapper) != variant['source_sha256'] or variant['frozen_source_sha256'] != FROZEN):
        raise ValueError('Numerical variant provenance failed')
    for name, digest in FROZEN.items():
        if sha(run/'source_snapshot'/name) != digest:
            raise ValueError('Frozen action source changed: '+name)
    stage = Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
    prim = stage.GetPrimAtPath(variant['physics_scene_path'])
    if prim.GetAttribute(variant['attribute']).Get() is not True:
        raise ValueError('Reopened Native USD has a different solver order')
    fixture = read(run/'recovery_fixture_v1.json')
    old_wrapper = run/'source_snapshot/sim5090_g1_recovery_v1.py'
    profiles = run/'source_snapshot/sim5090_recovery_profiles_v1.py'
    if (fixture['profile'] != variant['profile'] or fixture['frozen_controller_changed']
            or sha(old_wrapper) != fixture['source_sha256'] or sha(profiles) != fixture['profiles_sha256']):
        raise ValueError('Original fixture provenance failed')
    if fixture['fixture']['kind'] == 'lateral':
        parent.outcome_auditor = lateral
    archive = run/'audit_sources'
    archive.mkdir(exist_ok=True)
    for source in (Path(__file__), Path(parent.__file__)):
        target = archive/(sha(source)+'.py')
        if not target.exists():
            shutil.copyfile(source, target)
    result = parent.audit(run)
    result.update(schema='round4070-g.sim5090.solver-order-label-provenance.v1',
        auditor_sha256=sha(__file__), underlying_paired_auditor_sha256=sha(parent.__file__),
        physical_acceptance_changed=False, numerical_variant=ID)
    for path in (run/'solver_order_variant_v1.json', run/'g1_safety_scene.usd', wrapper,
            run/'recovery_fixture_v1.json', run/'effective_scene.json', old_wrapper, profiles,
            archive/(sha(parent.__file__)+'.py')):
        result['source_hashes'][str(path.relative_to(run))] = sha(path)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    run = parser.parse_args().run.resolve()
    target = run/'episode_labels_paired_v1.json'
    if target.exists():
        raise FileExistsError('Never replace independent labels')
    result = audit(run)
    write(target, result)
    print('SOLVER_ORDER_LABELS', result['labels'], result['fully_labeled_left_right_overall'], flush=True)

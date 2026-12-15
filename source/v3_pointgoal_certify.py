"""Offline-only calibration evidence. Native execution receives only a frozen rule."""
import json
import io
from contextlib import redirect_stdout

import numpy as np
import torch

from v3_features import load_chunks, read, sha, ROOT
from v3_navigation_partial_audit import doorway
from v3_physics import barrier
from v3_pointgoal_calibration import PLAN, design, CHECKPOINT, VERSION, BASE
from v3_pointgoal_policy import select_rule
from v3_shadow_replay import replay

POLICY=ROOT/f'reports/release/v3/POINTGOAL_A2_CALIBRATED_POLICY_V{VERSION}.json'


def require(ok,reason):
    if not ok:raise ValueError(reason)


def verify(job):
    run=job/'native'
    reg=read(job/'registration.json')
    outcome=read(job/'finished.json')
    summary=read(run/'summary.json')
    result=read(run/'ordinary_skill_result.json')
    require(outcome['native_complete'] and outcome['exit']==0 and summary['status']=='COMPLETED'
        and not summary['failures'] and not result['failures'], 'INCOMPLETE_NATIVE')
    require(sha(job/'protocol.json')==reg['protocol_sha256'] and
            sha(job/'scene.json')==reg['inputs']['scene_config']['sha256'], 'REGISTRATION_CHANGED')
    scene=read(job/'scene.json')
    require(read(run/'effective_scene.json')['asset']['scene_config']==scene['scene_config'] and
        scene['physical_config_id']==read(job/'allocation.json')['physical_id'],'PHYSICAL_CONFIG_CHANGED')
    events=read(run/'standing_result.json')['dock_events']
    require(read(run/'core_trial_result.json')['probe_complete'] and
            any(e['phase']=='final_settle' for e in events),'RETURN_UNCONFIRMED')
    f=read(run/'feedback_navigation.json')
    require(not f['sidewall_contacts'] and not read(run/'navigation_static_plane_diagnostic.json')['contact_events'],
            'STATIC_COLLISION')
    layers=read(run/'asset_evidence.json')['layer_hashes']
    require(len(layers)==5 and all(sha(path)==digest for path,digest in layers.items()),'ASSET_LAYER_CHANGED')
    evidence=dict(registration=sha(job/'registration.json'),exit_hash=sha(job/'finished.json'),
        physics=sha(run/'ordinary_skill_result.json'),stance=reg['inputs']['initial_pose']['sha256'],
        assets=sha(run/'asset_evidence.json'),layers=layers,scene_id=scene['physical_config_id'])
    if read(job/'allocation.json')['passage']:
        with np.load(run/'standing_trace.npz') as trace:
            evidence.update(doorway(run,trace,result))
        require(evidence['direct_full_body_step'] and f['stop_window_records'][-1]['settled']
            and not barrier(run)['exists'],'PASSAGE_UNPROVEN')
        return evidence
    require(events[-1]['reason']=='INDEPENDENT_A2_CALIBRATION_RETURNED','RETURN_FAILED')
    file=job/'r2m_shadow_replay.json'
    with redirect_stdout(io.StringIO()):match=read(file) if file.exists() else replay(run,CHECKPOINT)
    require(match['probability_match'] and match['checkpoint_sha256']==sha(CHECKPOINT)
        and match['online_shadow_sha256']==sha(run/'r2m_shadow.json'),'REPLAY_FAILED')
    _,legal,_=load_chunks(run,'legal_proprio_200hz')
    active=np.flatnonzero(legal['phase']=='ADVANCE')
    scores=read(run/'r2m_shadow.json')['rows']
    require(len(active) and np.all(np.diff(active)==1) and legal['valid'][active].all()
        and not legal['base_command'][active].any() and
        np.array_equal(legal['step'][active[::10]],[s['step'] for s in scores]),'CAUSAL_CLOCK_ERROR')
    evidence.update(scores=scores,stream=sha(file),barrier=barrier(run),frames=len(scores),
                    cutoff_step=int(legal['step'][active[-1]]))
    return evidence


def certify():
    torch.set_num_threads(1)
    plan=read(PLAN)
    require(plan==design(),'REGISTRATION_MISMATCH')
    rows={}
    for name,item in plan['jobs'].items():
        job=BASE/name
        if not (job/'finished.json').exists():continue
        require(read(job/'allocation.json')==item,'ALLOCATION_MISMATCH')
        rows[name]=verify(job)
        print(name,'audited',rows[name].get('frames'),flush=True)
    if len(rows)!=len(plan['jobs']):return
    probes={}
    for name,entry in rows.items():
        if 'scores' not in entry:continue
        if entry['barrier']['exists']:
            require(entry['barrier']['sealed'],'UNSEALED_APERTURE')
            entry['label']='BLOCKED'
        else:
            ref=name.removesuffix('_open')+'_reference'
            require(all(rows[ref][key]==entry[key] for key in ('scene_id','layers','stance')),
                    'UNMATCHED_REFERENCE')
            entry.update(label='PASSABLE',reference=ref)
        probes[name]=entry
    if VERSION==2:
        from v3_pointgoal_drop import simulate_drop
        rule=plan['policy']
        decisions={k:simulate_drop(e['scores'],rule) for k,e in probes.items()}
        print(decisions,flush=True)
        require(all(d['decision'] in ('UNDECIDED',probes[k]['label']) for k,d in decisions.items())
            and {'BLOCKED','PASSABLE'} <= {d['decision'] for d in decisions.values()},'DROP_RELEASE_FAILED')
    else:
        rule,decisions=select_rule(plan,probes)
    for entry in probes.values():entry.pop('scores')
    data=dict(schema='POINTGOAL_A2_POLICY_V1',scope='INDEPENDENT_ENGINEERING_CALIBRATION_ONLY',
        risk_certified=False,checkpoint_sha256=sha(CHECKPOINT),plan_sha256=sha(PLAN),
        policy_code_sha256=sha(ROOT/'scripts/round4070_g/v3_pointgoal_policy.py'),
        rule=rule,decisions=decisions,evidence=rows)
    if VERSION==2:data.update(drop_code_sha256=plan['drop_code_sha256'],release_gate_passed=True,revision=2)
    if POLICY.exists():require(read(POLICY)==data,'IMMUTABLE_POLICY_CHANGED')
    else:
        with POLICY.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
    print(rule,decisions)


if __name__=='__main__':certify()

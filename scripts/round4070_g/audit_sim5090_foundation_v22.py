"""Recompute a dated evidence snapshot from completed native records only."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw
from sim5090_falcon_foundation import ArmKinematics

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def audit():
    REPORT.mkdir(exist_ok=True)
    state=read(OUT/'PROGRESS_CHECKPOINT.json');rows=[]
    for record in state['completed']:
        if not record['id'].startswith(('foundation_v21','foundation_v22','foundation_v23')):continue
        path=OUT/'queue'/record['id']/'foundation_metrics.json'
        if not path.exists():continue
        result=read(path)
        for row in result['rows']:
            rows.append(dict(job=record['id'],**row,metrics_sha256=sha(path),criteria_sha256=result['criteria_sha256']))
    if rows:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (REPORT/'FOUNDATION_PAIRED_PHYSICAL_RESULTS.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
    # One actual native centroid/FK verification, full root rotation and all
    # actual joints. No extra geometric simulation or visual replay is run.
    run=OUT/'queue/foundation_v21_original_widerefs_paired';raw=load_raw(run)
    bank=read(OUT/'foundation_reference_bank_v1.json');kin=ArmKinematics(bank['urdf'])
    names=read(run/'native_contract.json')['joint_names'];errors=[]
    for idx in np.linspace(2000,len(raw['time'])-2,24,dtype=int):
        env=idx%6;root=raw['root'][idx,env];rot=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
        angles=dict(zip(names,raw['q'][idx,env]))
        for h,side in enumerate(('left','right')):
            t=kin.pose(side+'_rubber_hand',angles);p=t[:3,3]+t[:3,:3]@np.asarray(bank['palm_offsets'][h])
            errors.append(float(np.linalg.norm(root[:3]+rot@p-raw['palm'][idx,env,h])))
    native_fk=dict(samples=len(errors),max_error_m=max(errors),mean_error_m=float(np.mean(errors)),
        urdf_sha256=bank['urdf_sha256'],native_library_sha256=bank['native_library_sha256'],
        method='Actual200Hz q/root pose, fixed convex-vertex centroid; full3D root rotation. Not AABB tip or regenerated trial.')
    # Scientific plots are standalone artifacts, not altered observations.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=raw['episode_time'][:,0];m=(t>=12)&(t<20)
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    axes[0].plot(t[m],raw['root'][m,0,7],label='Raw200Hz pelvis world vx')
    axes[0].plot(t[m],raw['base_command'][m,0,0],label='Executed vx command');axes[0].set_ylabel('m/s');axes[0].legend()
    axes[1].plot(t[m],raw['palm_velocity'][m,0,0,0],label='Raw left palm world vx')
    axes[1].plot(t[m],raw['palm_velocity'][m,0,1,0],alpha=.7,label='Raw right palm world vx');axes[1].set_ylabel('m/s');axes[1].legend()
    knee=names.index('left_knee_joint');axes[2].plot(t[m],raw['q'][m,0,knee],label='Left knee')
    axes[2].set_ylabel('rad');axes[2].set_xlabel('Actual episode time(s)');axes[2].legend()
    fig.suptitle('Original FALCON + new references: gait and palm oscillation (no filtering)');fig.tight_layout()
    fig.savefig(REPORT/'FOUNDATION_RAW_GAIT_DIAGNOSIS.png',dpi=160);plt.close(fig)
    latest=[]
    for p in OUT.glob('queue/foundation_v2*/latest.json'):
        item=read(p);item['run']=p.parent.name
        item['actual_updates_in_run']=len(read(p.parent/'training_updates.json')) if (p.parent/'training_updates.json').exists() else 0
        latest.append(item)
    used=sum(len(read(p)) for p in OUT.rglob('training_updates.json'))
    protected=read(OUT/'continuation_v19_initial_state.json')['dirty_scene_sha256']
    changed=[name for name,digest in protected.items() if sha(ROOT/name)!=digest]
    import torch
    from sim5090_falcon_skill_model import FalconSkillActor
    original,_=FalconSkillActor.warm_start(ROOT/'external_inputs/falcon/g1_29dof.onnx','cpu',zero_upper=False)
    original=original.state_dict();deltas=[]
    for name in ('foundation_v22_joint_pilot8','foundation_v22_joint_motion64','foundation_v22_joint_varied_force192'):
        p=OUT/'queue'/name/'latest.json'
        if not p.exists():continue
        cp=read(p);saved=torch.load(cp['checkpoint'],map_location='cpu',weights_only=False)
        for branch in ('lower_body','upper_body'):
            keys=[k for k in original if k.startswith(branch)]
            delta=sum((saved['actor'][k]-original[k]).square().sum().item() for k in keys)**.5
            norm=sum(original[k].square().sum().item() for k in keys)**.5
            deltas.append(dict(job=name,branch=branch,absolute_l2=delta,relative_l2=delta/norm,
                checkpoint_sha256=cp['sha256'],bitwise_frozen=all(torch.equal(saved['actor'][k],original[k]) for k in keys)))
    gate_path=OUT/'stage1_foundation_v23_gate.json'
    stage1_passed=read(gate_path).get('stage1_passed') is True if gate_path.exists() else False
    passes=sum(len(read(p).get('pass_records',[])) for p in OUT.glob('queue/rgbd_v23*/cloth_skill_result.json'))
    result=dict(schema='SIM5090_FOUNDATION_EXECUTION_EVIDENCE_V22',snapshot_utc=datetime.now(timezone.utc).isoformat(),
        queue_status=state['status'],current_job=state.get('current_job'),completed=[r for r in state['completed'] if r['id'].startswith('foundation_')],
        raw_native_fk_verification=native_fk,latest_checkpoints=latest,
        actual_total_training_iterations=used,native_attempts=len(list(OUT.rglob('run_config.json'))),
        render_attempts=len(list(OUT.glob('render_baseline_*.log'))),ledger_last_event=read(OUT/'budget_ledger.json')['events'][-1],
        original_falcon_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
        protected_dirty_scene_plans=len(protected),protected_dirty_scene_hash_changes=changed,
        actual_actor_deltas=deltas,stage1_certified=stage1_passed,stage2_certified=False,
        new_stage2_native_whole_body_pass_evidence=passes,ordinary_cloth_repeatability_certified=False,
        supervision_paused=True,prior_video_total=3,maximum_videos=8,
        no_traversability_model=True,
        caution='Checkpoint/reward/process success does not certify skills. This is a dated snapshot; read live checkpoint for current queue state.')
    write(REPORT/'FOUNDATION_EXECUTION_EVIDENCE_V22.json',result)
    print(json.dumps(dict(native_fk=native_fk,status=state['status'],job=state.get('current_job'),updates=used),indent=2))
    return result


if __name__=='__main__':audit()

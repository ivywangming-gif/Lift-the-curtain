"""Offline reference truth / interaction / execution audit; never controller input."""
import argparse,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,read,write,sha,catalog,queue
OUT=D/'r2m_final_v1/quality_repair_v2'
ERRORS=['expa_r5_calibration_S6_REFERENCE_926e6113a2c4f1eb0025','expa_r5_calibration_S2_REFERENCE_ad6a1f9d75fe202dbee6']

def chunks_window(run,folder,start,end):
    index=read(run/folder/'index.json');arrays={}
    # Chunks contain 400 contiguous 200Hz observations. Read only overlaps.
    for n,c in enumerate(index['chunks']):
        if (n+1)*2<start-.05 or n*2>end+.05:continue
        with np.load(c['path']) as z:
            key='time' if 'time' in z else 'time_s';mask=(z[key]>=start)&(z[key]<=end)
            for k in z.files:arrays.setdefault(k,[]).append(z[k][mask])
    return index,{k:np.concatenate(v) for k,v in arrays.items()}

def audit(e,item):
    run=Path(item['run']);start=time.perf_counter()
    h=e['history']
    with np.load(h['observations_path']) as z:ts=z['timestamps'];obs=z['observations'];names=z['feature_names'].tolist()
    a,b=float(ts[0]),float(ts[-1]);scene=read(run/'effective_scene.json')['asset']['scene_config'];plane=scene['geometry']['center_x_m']
    with np.load(run/'standing_trace.npz') as z:
        t=z['time_s'];keep=(t>=a-.005)&(t<=b+.005);tip=z['tip'][keep];tt=t[keep];root=z['root'][keep];tilt=z['tilt'][keep];refs=z['reference_local'][keep];palm=z['palm'][keep]
        phase=z['phase'][keep]
    idx,raw=chunks_window(run,'legal_proprio_200hz',a-.025,b+.005)
    result=dict(episode_id=e['episode_id'],split=e['split'],scene=item['scene_family'],physical_family=e['physical_family'],label=e['label'],reference_truth_reliable=e['label']>=0,reference_reason=e.get('label_evidence',{}).get('reason'),history_source=h['observations_path'],history_sha256=h['observations_sha256'],start_s=a,end_s=b,duration_s=b-a,
        initial_depth_LR_cm=((tip[0,:,0]-plane)*100).tolist(),max_depth_LR_cm=((tip[:,:,0].max(0)-plane)*100).tolist(),actual_forward_progress_LR_cm=((tip[:,:,0].max(0)-tip[0,:,0])*100).tolist(),reference_progress_LR_cm=((refs[:,:,0].max(0)-refs[0,:,0])*100).tolist(),pelvis_xyz_range_cm=(np.ptp(root[:,:3],axis=0)*100).tolist(),pelvis_height_start_end_m=root[[0,-1],2].tolist(),maximum_tilt_rad=float(tilt.max()),tracking_rms_LR_rad=[],exported_effort_proxy_rms_LR=[],motor_events=read(run/'core_trial_result.json').get('blocked_reference_events',[]),probe_complete=read(run/'core_trial_result.json').get('probe_complete'),protocol=read(item['protocol']).get('expa_reference_response_revision'),alignment_revision=read(item['protocol']).get('core_alignment_readiness_revision'),initialization_mode=item['r5_design']['mode'],truth_not_model_input=True)
    for side in ['left','right']:
        js=[j for j,n in enumerate(idx['joint_names']) if n.startswith(side+'_') and any(k in n for k in ('shoulder','elbow','wrist'))]
        result['tracking_rms_LR_rad'].append(float(np.sqrt(np.mean((raw['q_cmd'][:,js]-raw['q'][:,js])**2))))
        js=[j for j,n in enumerate(names) if n.startswith('effort/'+side+'_') and any(k in n for k in ('shoulder','elbow','wrist'))]
        result['exported_effort_proxy_rms_LR'].append(float(np.sqrt(np.mean(obs[:,js]**2))))
    events=read(run/'standing_result.json').get('dock_events',[])
    result['end_exploration_events']=[{k:v for k,v in row.items() if k in ('time_s','previous','phase','reason')} for row in events if row.get('previous') in ('extend','hold')]
    near=[None,None];first=None;deformation=None;quiet=None
    if (run/'cloth_guard_200hz/index.json').exists() and (run/'cloth_states.npz').exists():
        _,guard=chunks_window(run,'cloth_guard_200hz',a,b)
        near=[float(guard['hand_'+side+'_node_aabb_gap_m'].min()) for side in ('left','right')]
        with np.load(run/'cloth_states.npz') as z:
            ct=z['time'];before=np.flatnonzero(ct<=a);during=np.flatnonzero((ct>=a)&(ct<=b));base=int(before[-1]);nodes=z['positions'];deformation=float(np.linalg.norm(nodes[during]-nodes[base],axis=-1).max());quietids=np.flatnonzero((ct>=a-1)&(ct<=a));quiet=float(np.linalg.norm(nodes[quietids]-nodes[base],axis=-1).max())
            # AABB near-hand proxy alone is not a contact certificate. Require
            # observed deformation above the registered quiet baseline too.
            for j in during:
                gt=np.argmin(abs(guard['time_s']-ct[j]));prox=min(guard['hand_'+s+'_node_aabb_gap_m'][gt] for s in ('left','right'))
                deform=float(np.linalg.norm(nodes[j]-nodes[base],axis=-1).max())
                if prox<=.005 and deform>=.01 and quiet<=.005:first=float(ct[j]);break
    else:
        # Bare rigid wall: independent fixed geometry, tip-front proximity is
        # diagnostic only; do not infer contact from a global callback count.
        front=plane+(scene.get('wall')or{}).get('initial_gap_m',0)
        ids=np.flatnonzero(tip[:,:,0].max(1)>=front-.005)
        if len(ids):first=float(tt[ids[0]])
    face_proxy=None
    if first is None and deformation is not None and deformation>=.01 and quiet<=.005 and min(near)<=.03:
        # Reuse the already implemented exact feasible-triangle/AABB witness.
        # Sparse vertices can miss a face passing near the hand, without any
        # change to the existing 5mm proxy tolerance or physical protections.
        face_proxy=e.get('label_evidence',{}).get('interaction',{}).get('face_proxy')
        if face_proxy is None:
            from audit_sim5090_expa_face_proximity import audit as face_audit
            face_proxy=face_audit(run,h,OUT/'face_audits')
        for witness in face_proxy.get('witnesses',[]):
            stamp=float(witness['time_s']);j=int(np.argmin(abs(ct-stamp)))
            if a<=stamp<=b and np.linalg.norm(nodes[j]-nodes[base],axis=-1).max()>=.01:
                first=stamp if first is None else min(first,stamp)
    result.update(near_hand_aabb_gap_LR_m=near,cloth_deformation_m=deformation,quiet_motion_m=quiet,first_credible_interaction_s=first,credible_interaction=first is not None,
        face_proximity_proxy=None if face_proxy is None else {k:face_proxy.get(k) for k in ('artifact','valid_proximity_proxy','first_near_proxy_s','direct_contact_certified','tolerance_m')},
        evidence_type='quiet cloth deformation + near-hand proxy; not native contact certificate' if deformation is not None else 'rigid tip/front proximity; diagnostic geometry',
        strict_interaction_gate_passed=bool(first is not None and e['label']>=0),
        insufficient_reason=None if first is not None else 'REFERENCE_TRUTH_VALID_BUT_EFFECTIVE_PROBE_INTERACTION_NOT_PROVEN',
        actual_execution_complete=read(run/'ordinary_skill_result.json').get('phase')=='complete',
        audit_wall_s=time.perf_counter()-start)
    # The node/AABB proxy omits cooked collision offsets. Failure of this
    # conservative test cannot certify absence of physical interaction.
    clearly_remote=bool(deformation is not None and deformation<.01 and min(near)>.03)
    result['clearly_remote_without_deformation']=clearly_remote
    result['evidence_tier']=('INTERACTION_PROXY_OBSERVED_SUFFICIENCY_UNCERTIFIED' if first is not None else
        'REMOTE_WITHOUT_DEFORMATION_REVIEW_TERMINAL_SUPERVISION' if clearly_remote else
        'COLLISION_OFFSET_AND_INFORMATION_SUFFICIENCY_UNRESOLVED')
    result['automatic_label_change']=False
    if first is None and result['motor_events']:result['hold_before_credible_interaction']=True
    return result

def main():
    import os
    if os.environ.get('R2M_QUALITY_AUDIT_RUNTIME')!='1':
        env=queue.runtime_environment();env['R2M_QUALITY_AUDIT_RUNTIME']='1';os.execve(sys.executable,[sys.executable,__file__,*sys.argv[1:]],env)
    ap=argparse.ArgumentParser();ap.add_argument('--cohort');ap.add_argument('--limit',type=int);args=ap.parse_args()
    cp=Path(args.cohort) if args.cohort else D/'r2m_final_v1/cohorts/7031468a91dafb212efd6028c9ec5ae6e2514c12ce4af05dbf728b0c01807fef.json'
    c=read(cp);items={i['id']:i for i in catalog()};rows=[];start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    for e in c['episodes'][:args.limit]:
        try:r=audit(e,items[e['episode_id']])
        except Exception as exc:r=dict(episode_id=e['episode_id'],audit_error=repr(exc),strict_interaction_gate_passed=False)
        rows.append(r)
        if len(rows)%25==0:print(json.dumps(dict(completed=len(rows),wall_s=time.perf_counter()-start)),flush=True)
    summary=dict(episodes=len(rows),credible_interaction=sum(r.get('credible_interaction',False) for r in rows),insufficient=sum(not r.get('credible_interaction',False) and not r.get('audit_error') for r in rows),audit_errors=sum(bool(r.get('audit_error')) for r in rows),hold_before_credible_interaction=sum(r.get('hold_before_credible_interaction',False) for r in rows),scenes={s:dict(n=sum(r.get('scene')==s for r in rows),credible=sum(r.get('scene')==s and r.get('credible_interaction',False) for r in rows)) for s in sorted({r.get('scene','ERROR') for r in rows})},wall_s=time.perf_counter()-start)
    summary['evidence_tiers']=dict(Counter(r.get('evidence_tier','AUDIT_ERROR') for r in rows))
    summary['clearly_remote_by_split_label']=dict(Counter(f'{r["split"]}:{r["label"]}' for r in rows if r.get('clearly_remote_without_deformation')))
    summary['not_proven_is_not_no_contact']=True
    target=OUT/'PROBE_QUALITY_225.json'
    if target.exists():
        backup=OUT/'audit_revisions'/f'{sha(target)}.json';backup.parent.mkdir(exist_ok=True)
        if not backup.exists():backup.write_bytes(target.read_bytes())
    write(target,dict(utc=queue.now(),source_cohort=str(cp),source_sha256=sha(cp),audit_source_sha256=sha(Path(__file__)),summary=summary,rows=rows,raw_data_and_reference_labels_unchanged=True,physical_truth_for_audit_only=True))
    print(json.dumps(summary,indent=2));print(json.dumps([r for r in rows if r['episode_id'] in ERRORS],indent=2))
if __name__=='__main__':main()

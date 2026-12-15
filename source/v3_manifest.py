"""Accumulate physical evidence, then assign independent development references."""
import csv,json,sys,traceback
from pathlib import Path
import numpy as np
from v3_features import DATA,OUT,INHERITED,locate,read,write,sha,replay
from v3_design import jobs,physical
from v3_navigation_audit import audit as nav_audit
from v3_physics import interaction,barrier


def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def reference(run):
    """No decision, duration, model score or unload signal is accepted as a reference."""
    board=barrier(run)
    if board['sealed']:return 'B','USD_STATIC_SEAL',board
    return 'U','PENDING_PASSAGE',board


def passage_proof(probe,ref):
    wrapped=read(ref.parent/'finished.json')
    if wrapped.get('exit')!=0 or wrapped.get('exception'):
        return 'U','UNVERIFIED_PASSAGE_WRAPPER_EXIT',dict(source=str(ref),
            recorded_child_exit=wrapped.get('exit'),
            reason='Independent passage result cannot supervise without a recorded successful Native child exit.')
    native=read(ref/'summary.json')
    if native.get('status')!='COMPLETED' or native.get('failures'):
        return 'U','UNVERIFIED_PASSAGE_NATIVE_COMPLETION',dict(source=str(ref),native_status=native.get('status'))
    for file in ['scene.json']:
        if read(probe.parent/file)['scene_config']!=read(ref.parent/file)['scene_config']:raise ValueError('Mismatched passage configuration')
    def actual(run):return read(run/'effective_scene.json')['asset']['scene_config']
    if actual(probe)!=actual(ref) or barrier(ref)['exists']:raise ValueError('Mismatched physical scene')
    if read(probe/'asset_evidence.json')!=read(ref/'asset_evidence.json'):raise ValueError('Robot changed')
    a,b=[read(run.parent/'registration.json') for run in (probe,ref)]
    if a['files']['initial_pose']!=b['files']['initial_pose']:raise ValueError('Different recorded stance')
    if read(ref.parent/'protocol.json')['r2m_execution_mode']!='A1-Passage':raise ValueError('Not an independent passage run')
    result=read(ref/'ordinary_skill_result.json');f=read(ref/'feedback_navigation.json')
    passing=[r for r in result['full_body_passage_records'] if r['full_body'] and r['inside_original_width'] and r['native_all_body_min_x']>.8]
    verified=bool(passing and result['acceptance']['passage'] and not result['failures'] and result['phase']=='complete'
                  and not result['physical_error'] and not result['technical_error'] and not f['sidewall_contacts']
                  and f['stop_window_records'] and f['stop_window_records'][-1]['settled'])
    proof=dict(source=str(ref),result_sha256=sha(ref/'ordinary_skill_result.json'),
        physical_passage=verified,first_passage=passing[0] if passing else None,minimum_side_clearance_m=result['feedback_v34']['min_wall_aabb_clearance_m'],
        scope='Full body through original aperture and stable stop. Final PointGoal precision separately scored.')
    return ('P' if verified else 'U'),('A1_PASSAGE_PHYSICAL' if verified else 'UNRESOLVED_PASSAGE'),proof


def summarize(name):
    run=locate(name);dest=OUT/name;reg=read(run.parent/'registration.json');row=reg['row'];final=read(run.parent/'finished.json')
    ordinary=final.get('ordinary_skill_result',{});trial=final.get('core_trial_result',{});s=final.get('summary',{})
    mode=read(run.parent/'protocol.json')['r2m_execution_mode']
    r=dict(id=name,family=row['family'],scene=row['scene'],split=row['split'],mode=mode,raw=str(run),
        protocol='RECOVERY_COUPLED_V3',protocol_hash=sha(run.parent/'protocol.json'),physical_id=read(run.parent/'scene.json')['physical_config_id'],
        model_commit=None,credit_for_unload=False,formal_eligible=False,reference='U',usable=False,
        exit=final.get('exit'),native_steps=s.get('native_physics_steps',final.get('ordinary_progress',{}).get('physics_steps')),
        elapsed_s=final['elapsed_s'],worker_s=final.get('worker_wall_s'),simulator_s=s.get('wall_s'),gpu_mib=final.get('peak_board_MiB'),
        worker_peak=s.get('resource_peak'),physical_error=ordinary.get('physical_error'),technical_error=ordinary.get('technical_error'),
        end_phase=ordinary.get('phase'),probe_complete=trial.get('probe_complete'),failure=final.get('failure'),
        accounting='ENGINEERING' if row['split']=='engineering' else 'REFERENCE_ONLY' if row['passage'] else 'DEVELOPMENT_PROBE')
    if not s or final.get('exit') != 0 or final.get('exception') or not ordinary:
        detail=final.get('exception') or str(final.get('failure'))
        if final.get('exit') is None:detail='NATIVE_CHILD_EXIT_STATUS_UNAVAILABLE; '+detail
        elif final.get('exit') != 0:detail=f'NATIVE_CHILD_EXIT_{final.get("exit")}; '+detail
        r.update(outcome='TECHNICAL_INCOMPLETE',detail=detail);return r
    r['outcome']='CLEAN'
    if ordinary['technical_error']:
        reason=ordinary['technical_error'];r['outcome']='TASK_FAILURE' if ('TIME_BUDGET' in reason or 'STABILITY_TIMEOUT' in reason or 'NOT_SETTLED' in reason) else 'TECHNICAL_INCOMPLETE'
    if ordinary['physical_error'] or ordinary['failures']:r['outcome']='PHYSICAL_FAILURE_OR_GUARD'
    if ordinary['phase']!='complete' and r['outcome']=='CLEAN':r['outcome']='TASK_FAILURE'
    if row.get('passage') and ordinary.get('failures'):
        r['guard_evidence']=ordinary['failures']
        return r
    if not trial.get('probe_complete'):return r
    try:
        m=read(run/'recovery_metrics.json')
        assert m['raw_legal_chunks_sha256_verified'] and s['actual_updates']==0
        assert read(run/'solver_parameter_readback.json')[0]['position']==32 and read(run/'solver_parameter_readback.json')[0]['velocity']==8
        assert read(run/'effective_scene.json')['asset']['scene_config']==read(run.parent/'scene.json')['scene_config']
        if name!='empty':assert physical(row)['physical_config_id']==r['physical_id']
        if not (dest/'timing.json').exists():replay(name)
        tm=read(dest/'timing.json')
        if not (dest/'interaction.json').exists():interaction(name)
        ph=read(dest/'interaction.json');history=tm['history']
        assert history['observations_sha256']==sha(history['observations_path'])
        r.update(history=history,executed=str(dest/'executed_50hz.npz'),executed_sha256=tm['executed_50hz_sha256'],
                 controller_end=tm['controller_end'],end_s=tm['cutoff_s'],last_available_20hz_s=tm['last_20hz_s'],
                 sample_count=tm['samples'],ticks=tm['n200'],interaction=ph,recovered=m['new_kinematic_recovery'],
                 release=m['release_certified'],passage=m['passage_acceptance'],timing=str(dest/'timing.json'))
        if row['passage'] and (run/'core_navigation_map.json').exists() and (run/'feedback_navigation.json').exists():
            if not (dest/'navigation.json').exists():nav_audit(name)
            if (dest/'navigation.json').exists():r['navigation']=read(dest/'navigation.json')
        if r['accounting']!='DEVELOPMENT_PROBE':return r
        assert mode=='A1-Probe' and not (run/'rgbd_frames').exists() or (mode=='A1-Probe' and not any((run/'rgbd_frames').glob('*.npz')))
        label,why,proof=reference(run)
        if label=='U':
            for ref_id in (name+'_ref',name+'_ref_retry'):
                ref=DATA/ref_id/'native'
                if not (ref.parent/'finished.json').exists() or not (ref/'ordinary_skill_result.json').exists():continue
                next_label,next_why,next_proof=passage_proof(run,ref)
                if next_label=='P':
                    label,why,proof=next_label,next_why,next_proof
                    break
                if next_proof.get('physical_passage') is False:
                    proof=dict(next_proof,failed_reference_id=ref_id)
                    why=next_why
        r.update(reference=label,label_source=why,proof=proof)
        r['usable']=bool(label in ('P','B') and r['outcome']=='CLEAN' and r['recovered'] and ph.get('interaction_ok')
            and (label!='B' or ph.get('independent_rigid_evidence')))
    except Exception:
        r.update(audit_error=traceback.format_exc(),usable=False)
    return r


def collect(dst,names=None):
    dst.mkdir(parents=True,exist_ok=True);rows=[]
    entries=(sorted((DATA/name/'finished.json' for name in names)) if names is not None
             else sorted(DATA.glob('*/finished.json')))
    for entry in entries:
        if not entry.is_file():
            rows.append(dict(id=entry.parent.name,raw=str(entry.parent),
                audit_error='MISSING_FINISHED_RECORD',usable=False,reference='U'))
            continue
        name=entry.parent.name
        try:r=summarize(name)
        except Exception:r=dict(id=name,raw=str(entry.parent),audit_error=traceback.format_exc(),usable=False,reference='U')
        if r.get('audit_error'):print(name,r['audit_error'][-530:])
        rows.append(r)
    write(dst/'manifest.json',dict(revision='V3_4070_DEV_01',online_commit=None,formal=False,
        split_unit='physical outer family',supervision='independent passage or fixed sealed aperture, subject to separate interaction checks',
        attempts=rows,eligible=[r['id'] for r in rows if r['usable']]))
    flat=[]
    for row in rows:
        rec={k:v for k,v in row.items() if not isinstance(v,(dict,list)) and k not in ('audit_error','detail')}
        for k in ['near_ticks','hand_local_dx_mm','first_2mm_s','bilateral_10mm','min_hand_local_cloth_wall_mm']:
            rec[k]=row.get('interaction',{}).get(k)
        flat.append(rec)
    table(dst/'runs.csv',flat)
    print('Attempts',len(rows),'usable',[(r['id'],r['reference']) for r in rows if r['usable']],'pending',[r['id'] for r in rows if r.get('label_source')=='PENDING_PASSAGE'])
    return rows
if __name__=='__main__':collect(Path(sys.argv[1]).resolve())

"""Resume concrete new-protocol Train tasks, without reopening the old cohort.

Pass labels require the existing independent full-body/PointGoal/release proof.
Probe-only histories stay unknown here; no motor hold is relabelled BLOCKED.
"""
import copy,os,fcntl
from pathlib import Path
from run_sim5090_core_alignment import OUT,BASE,REP,queue,register
from run_sim5090_core_recovery import asset
from run_sim5090_v1 import read,write,sha
from sim5090_core_dataset import history,_passage_proof

STATE=OUT/'ALIGNED_RESEARCH_CHECKPOINT_V3.json'
COHORT=OUT/'aligned_research_cohort_v3.json'


def prepare_task(sid,family,mass,role,seed):
    job,item=asset(sid,family,'train',mass,1.28,role,seed)
    template=OUT/'protocols/ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_r6_s7364.json'
    p=copy.deepcopy(read(template));p.update(core_role='probe'if role=='probe'else'reference_pass',passage_side='center'if role=='probe'else role.split('_')[1],core_protocol_data_version='CORE_V3R6_ALIGNED_RESEARCH_TRAIN')
    name=f'ordinary_core_aligned_v3_{family}_{sid}_{role}_s{seed}'
    pp=OUT/'protocols'/(name+'.json');write(pp,p)
    job.update(id=name,standing_protocol=str(pp),episode_s=180.,controlled_initialization=False)
    item.update(id=name,protocol=str(pp),run=str(BASE/'ordinary_skills_queue'/name),acquisition_contract='CORE_V3R6_ALIGNED_RESEARCH_TRAIN',formal_eligible=False,protocol_revision='RGBD_MIRROR_ALIGNMENT_V3R6',controlled_initialization=False,protocol_template_sha256=sha(template))
    return job,item


def snapshot(items):
    rows=[]
    for item in items:
        run=Path(item['run']);row=dict(item,status='NOT_RUN',labels={'left':-1,'right':-1})
        if(run/'ordinary_skill_result.json').exists():
            actual=read(run/'ordinary_skill_result.json');row.update(status='TECHNICAL_STOP'if actual.get('physical_error')or actual.get('technical_error')else'ACTUAL_NATIVE_COMPLETE'if actual.get('acceptance',{}).get('full_return')else'EXECUTION_INCOMPLETE',physical_error=actual.get('physical_error'),technical_error=actual.get('technical_error'),native_steps=actual.get('native_steps'))
            try:row['history']=history(run)
            except Exception as e:row['history_error']=repr(e)
            if item['role'].startswith('reference_') and not row.get('history_error') and actual.get('acceptance',{}).get('full_return')is True:
                proof=_passage_proof(run)
                if proof:
                    side=item['role'].split('_')[1];row['labels'][side]=1;row['independent_passage_proof']=proof
        rows.append(row)
    write(COHORT,dict(schema='CORE_V3R6_ALIGNED_RESEARCH_TRAIN_ONLY',rows=rows,old_cohort_mixed=False,unknown_is_not_blocked=True,formal_comparison_ready=False,physical_split='TRAIN_ONLY_DEVELOPMENT',eligibility='New grouped manifest and independent Validation/Calibration/Test/Confirmation configurations required before formal comparison.'))
    return rows


def main():
    if (OUT/'core_v4/SCOPE.json').exists():
        raise RuntimeError('CORE_V4_SCOPE_ACTIVE: preserve completed V3 tasks; use run_sim5090_core_v4.py, no new topology collection')
    with (OUT/'aligned_research_v3.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        actual=read(REP/'ALIGNMENT_PAIRED_ACTUAL_V3.json')
        assert actual['variant']=='rgbd_r6'
        good=[r for r in actual['rows']if r['status']=='AUDITED'and r.get('full_return')is True and r.get('probe_complete')is True and not r.get('physical_error')and not r.get('technical_error')and abs(r['left_minus_right_depth_m'])<.02]
        if not {'BI_B_WALL_NOWALL','BI_B_WALL_06CM'}<={r['scene_id']for r in good}:raise RuntimeError('NEED_ACTUAL_PAIRED_ALIGNMENT_EVIDENCE')
        free=BASE/'ordinary_skills_queue/ordinary_core_align_v3_BI_B_WALL_NOWALL_rgbd_no_contact_control_s7366'
        fr=read(free/'ordinary_skill_result.json');fc=read(free/'core_trial_result.json')
        if fr.get('physical_error')or fr.get('technical_error')or fr.get('acceptance',{}).get('full_return')is not True or min(fc['per_hand_peak_reference_fraction'])<.95 or fc['blocked_reference_events']:
            raise RuntimeError('RGBD_NO_CONTACT_CONTROL_MUST_EXCLUDE_SPURIOUS_MOTOR_HOLDS')
        specs=[('BI_B_WALL_NOWALL','aligned_train_ordinary252',.252,'reference_left',7365),('BI_B_WALL_NOWALL','aligned_train_ordinary252',.252,'reference_right',7365),('BI_D_DENSITY_HIGH','aligned_train_heavy320',.32,'probe',7365),('BI_D_DENSITY_HIGH','aligned_train_heavy320',.32,'reference_left',7365),('BI_D_DENSITY_HIGH','aligned_train_heavy320',.32,'reference_right',7365),('BI_B_WALL_06CM','aligned_train_wall06',.252,'probe',7365)]
        specs +=[(sid,'aligned_train_topology',.252,'probe',7365)for sid in('BI_C_THREE_MISSING_BOTTOM_LEFT','BI_C_THREE_MISSING_BOTTOM_RIGHT')if sid in {r['scene_id']for r in good}]
        marker=OUT/'alignment_v3r6_research_restart_registration.json'
        if marker.exists():
            reg=read(marker);catalog=read(OUT/'job_catalog_v1.json')['jobs'];items=[i for i in catalog if i['id']in reg['ids']]
        else:
            pairs=[prepare_task(*s)for s in specs]
            heavy_probe=next(j['id']for j,i in pairs if i['scene_id']=='BI_D_DENSITY_HIGH'and i['role']=='probe')
            for j,i in pairs:
                if i['scene_id']=='BI_D_DENSITY_HIGH'and i['role'].startswith('reference_'):j['requires_acceptance']=[dict(id=heavy_probe,field='full_return')]
            reg=register('alignment_v3r6_research_restart',pairs);items=[i for j,i in pairs]
        while True:
            cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json');done={r['id']for r in cp['completed']};pending=[i['id']for i in items if i['id']not in done]
            rows=snapshot(items);write(STATE,dict(status='RUNNING_ALIGNED_NEW_PROTOCOL_RESEARCH'if pending else'REGISTERED_BATCH_ENDED_RESEARCH_NOT_COMPLETE',utc=queue.now(),pid=os.getpid(),remaining_ids=pending,registration=reg,old_protocol_held=True,raw_runs_completed=sum(r['status']!='NOT_RUN'for r in rows),verified_pass_labels=sum(1 in r['labels'].values()for r in rows),cohort_path=str(COHORT),training_started=False,research_complete=False))
            if not pending:return
            queue.run_queue(reg['manifest'],recover=True,max_jobs=1)
            cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
            if cp.get('boundary_stop_requested')or cp['status']in('GLOBAL_RESOURCE_STOP','ZERO_STEP_CIRCUIT_BREAKER','PREFLIGHT_STOP_NO_NATIVE_CHARGE'):raise SystemExit(cp['status'])


if __name__=='__main__':main()

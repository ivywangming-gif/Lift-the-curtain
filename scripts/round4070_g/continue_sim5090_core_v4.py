"""Recoverable V4 experiment -> P reference -> fit -> video -> diverse draws.

Only concrete new IDs receive incremental grants. Native work and rendering
are serial. The historical single-Kit lock, ledger and resource guards apply.
"""
import argparse, collections, fcntl, os, subprocess, sys, time
from pathlib import Path
from run_sim5090_core_v4 import *

LIVE=V/'CONTINUOUS_CHECKPOINT.json'


def state(status,**kw):
    write(LIVE,dict(utc=queue.now(),pid=os.getpid(),status=status,research_complete=False,**kw))


def cpu(script,*args):
    queue.resources()
    with (V/'continuous_cpu.log').open('a')as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/round4070_g'/script),*map(str,args)],
                       cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)


def collect():
    state('OFFLINE_ACTUAL_PHYSICS_AND_CAUSAL_HISTORY_AUDIT')
    cpu('analyze_sim5090_core_v4.py')
    cpu('sim5090_core_v4_dataset.py','--catalog',CAT,'--output',V/'cohort.json','--protocol','CORE_V4_DOCK_40_Q06_HOLD80')
    return read(V/'cohort.json')


def train_if_supported(cohort):
    labeled=[e for e in cohort['episodes']if e['label']>=0 and not e.get('disabled_reason')]
    if {e['label']for e in labeled if e['split']=='train'}!={0,1}:
        state('CLASSIFIER_WAITING_FOR_REAL_TRAIN_P_AND_B',counts=cohort['summary']);return
    # Ignore collection timestamps: resuming an unchanged real cohort must not
    # create another training batch simply because the audit ran again.
    def identity(c):
        return queue.digest(dict(protocols=c['protocol_versions'],episodes=[
            {k:e[k]for k in('episode_id','split','physical_config_id','physical_family','label','history','label_evidence')}
            for e in c['episodes']]))
    key=identity(cohort)
    # Also recognize the first live service's timestamp-keyed directories;
    # immutable trained checkpoints need not be moved or trained a second time.
    for saved in (V/'training').glob('*/cohort_snapshot.json'):
        if (saved.parent/'results.json').exists()and identity(read(saved))==key:
            write(V/'LATEST_TRAINING.json',dict(output=str(saved.parent),cohort_sha256=sha(saved),results_sha256=sha(saved.parent/'results.json'),scope='Existing identical real cohort; no repeated fit'))
            return
    destination=V/'training'/key[:12]
    destination.mkdir(exist_ok=True,parents=True)
    # Trainer deliberately rejects nonempty outputs without its own manifest.
    # Pin the input cohort beside outputs, rather than pre-populating them.
    snapshots=V/'training_cohorts';snapshots.mkdir(exist_ok=True)
    snapshot=snapshots/(key+'.json')
    if not snapshot.exists():snapshot.write_bytes((V/'cohort.json').read_bytes())
    state('ACTUAL_BINARY_TRAINING',output=str(destination),cohort_sha256=sha(snapshot))
    cpu('train_sim5090_core_v4.py','--cohort',snapshot,'--output',destination,'--mode','exploratory','--epochs','12')
    write(V/'LATEST_TRAINING.json',dict(output=str(destination),cohort_sha256=sha(snapshot),results_sha256=sha(destination/'results.json'),scope='Exploratory actual fits; no risk calibration, final ranking or Test claims'))


def milestone_videos():
    from render_sim5090_core_v4 import render
    normal='ordinary_core_v4_safepair_q06_h80_BI_B_WALL_NOWALL_d040_probe_s7364'
    wall='ordinary_core_v4_safepair_q06_h80_BI_B_WALL_06CM_d040_probe_s7364'
    reference='ordinary_core_v4_ref_q06_h80_BI_B_WALL_NOWALL_d040_reference_right_s7364'
    specs=[]
    for episode,name in [(normal,'01_rgbd_closer_dock_full_return'),(reference,'02_ordinary_cloth_probe_and_registered_reference'),(wall,'03_hidden_wall6_response_hold_return')]:
        run=BASE/'ordinary_skills_queue'/episode
        if (run/'ordinary_skill_result.json').exists() and (run/'cloth_states.npz').exists():specs.append((episode,name))
    state('RENDERING_REAL_ROBOT_AND_CLOTH_RECORDINGS',sources=[s[0]for s in specs])
    render(specs)


def failure_fuse():
    """Isolate repeated local failures; never silently retry the same ID."""
    failures=collections.defaultdict(list)
    for item in read(CAT)['jobs']:
        if item['protocol_revision']!='CORE_V4_DOCK_40_Q06_HOLD80':continue
        p=Path(item['run'])/'ordinary_skill_result.json'
        if not p.exists():continue
        result=read(p);reason=result.get('physical_error')or result.get('technical_error')
        if reason:failures[(item['scene_id'],str(reason))].append(item['id'])
    isolated={sid for (sid,reason),ids in failures.items()if len(ids)>=2}
    write(V/'LOCAL_ISOLATION.json',dict(utc=queue.now(),no_automatic_retries=True,
          rows=[dict(scene_id=sid,reason=reason,ids=ids,isolated=len(ids)>=2)for (sid,reason),ids in failures.items()]))
    return isolated


def diverse_draws():
    # Same-family wall/no-wall pairs stay in ONE split. Parameters truly alter
    # physical mass/width; a seed alone is never counted as a new configuration.
    draws=[('train',.226,1.24),('train',.278,1.40),('train',.342,1.36),
           ('validation',.264,1.32),('validation',.374,1.30),
           ('calibration',.248,1.44),('test',.292,1.38),('confirmation',.324,1.46)]
    registry=V/'DRAW_REGISTRY.json'
    frozen=dict(schema='CORE_V4_INDEPENDENT_PHYSICAL_DRAWS',protocol='CORE_V4_DOCK_40_Q06_HOLD80',
                ordered_draws=[dict(draw=k+1,split=s,mass_kg_m2=m,width_m=w)for k,(s,m,w)in enumerate(draws)],
                model_selection_splits=['train','validation'],calibration_test_confirmation_never_opened_by_trainer=True,
                fixed_wall_6_matched_outer_physics=True,no_topology_tasks=True,reference_protocol='CORE_V4_RGBD_DIRECT_RIGHT_V1')
    if registry.exists():assert read(registry)==frozen
    else:write(registry,frozen)
    for k,(split,mass,width)in enumerate(draws,1):
        isolated=failure_fuse();tag=f'draw{k:03d}';family=f'v4_outer_{k:03d}_{split}'
        pairs=[prepare(sid,.04,mass=mass,width=width,role=role,seed=7400+2*k,split=split,tag=tag,family=family,quality='q06_h80')
               for sid,role in [('BI_B_WALL_NOWALL','reference_right'),('BI_B_WALL_NOWALL','probe'),('BI_B_WALL_06CM','probe')]
               if sid not in isolated]
        # Do not expand negative-only acquisition while no registered direct P
        # has actually succeeded. Other positive families remain independent.
        cohort=read(V/'cohort.json')
        if not any(e['label']==1 for e in cohort['episodes']):pairs=[p for p in pairs if p[1]['scene_id']=='BI_B_WALL_NOWALL']
        if not pairs:continue
        state('RUNNING_NEW_PHYSICAL_DRAW',draw=k,split=split,ids=[j['id']for j,i in pairs])
        run_group('physical_'+tag,pairs)
        cohort=collect()
        # Refit at informative cohort milestones, not after every duplicate seed.
        if k in(2,5,8):train_if_supported(cohort)
    for sid in ('BI_E_PVC_INDEPENDENT_PROXY','BI_E_OPEN_MESH_PROXY','BI_F_TOP_RAIL'):
        if sid in failure_fuse():continue
        pairs=[prepare(sid,.04,mass=.26,width=1.36,role=role,seed=7450,tag='proxy',family='v4_proxy_'+sid,quality='q06_h80')for role in('reference_right','probe')]
        state('RUNNING_EXISTING_PROXY_BUILDER',scene_id=sid)
        run_group('proxy_'+sid,pairs);collect()


def main():
    V.mkdir(exist_ok=True,parents=True)
    with (V/'continuous_supervisor.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Wait at a real task boundary. This process consumes no Kit resources.
        with (V/'coordinator.lock').open('a+')as native:
            state('WAITING_FOR_EXISTING_MATCHED_GROUP_BOUNDARY')
            fcntl.flock(native,fcntl.LOCK_EX)
        if (V/'STOP_AFTER_CURRENT.json').exists():
            (V/'STOP_AFTER_CURRENT.json').rename(V/'STOP_AFTER_CURRENT_handled.json')
        state('RUNNING_BOUNDED_RESPONSE_SAFE_PAIR')
        run('safe-pair',.04,'q06_h80')
        normal=next(i for i in read(CAT)['jobs']if 'safepair_q06_h80_BI_B_WALL_NOWALL' in i['id'])
        r=read(Path(normal['run'])/'ordinary_skill_result.json')
        if r.get('physical_error')or r.get('technical_error')or not r.get('acceptance',{}).get('full_return'):
            raise RuntimeError('NEW_BOUNDED_REFERENCE_FAILED_ORDINARY_CONTROL')
        previous=V/'SELECTED_PROTOCOL.json'
        if previous.exists()and read(previous).get('protocol_revision')!=normal['protocol_revision']:
            archive=V/'SELECTED_PROTOCOL_previous_Q06.json'
            if not archive.exists():archive.write_bytes(previous.read_bytes())
        write(previous,dict(protocol_revision=normal['protocol_revision'],registered=True,reference_protocol=normal['reference_protocol'],
              source_run=normal['id'],protocol_path=normal['protocol'],protocol_sha256=sha(normal['protocol']),
              reason='Observed wall6 continued-reference failure; finite0.8s first-motor-HOLD information budget, ordinary native control full return verified; physical protection unchanged',utc=queue.now()))
        run('references',.04,'q06_h80')
        cohort=collect();train_if_supported(cohort);milestone_videos()
        diverse_draws()
        state('REGISTERED_DRAWS_ENDED_RESEARCH_NOT_COMPLETE',counts=read(V/'cohort.json')['summary'],resume_command='same entry is idempotent; new draws require explicitly registered physical configurations')


if __name__=='__main__':
    try:main()
    except BlockingIOError:
        print('Existing V4 coordinator owns the experiment; no duplicate worker or checkpoint rewrite.',flush=True)
    except Exception as e:
        state('STOPPED_ON_CONCRETE_TECHNICAL_FAULT',error=repr(e),raw_records_preserved=True)
        raise

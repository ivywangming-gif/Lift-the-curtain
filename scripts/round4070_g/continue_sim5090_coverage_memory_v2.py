"""Coverage-first append-only natural V4 execution; same 53 original builders.

One Kit process, unchanged action and safety, actual independent side outcomes.
Related/mirrored/matched scenes of a physical draw share a split. No promotion
of UNKNOWN, no model control, no reuse of old density jobs.
"""
import copy
from datetime import datetime, timezone
import fcntl
import json
import shlex
import shutil
import subprocess
import sys
import traceback

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment, builder_ready_scenes
from continue_sim5090_natural_density_v1 import canonical, supplement_wall

HERE = ROOT/'scripts/round4070_g'
OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER = OUT/'continuations/v4_17_coverage_predictive_memory'
ROLES = ('train', 'validation', 'calibration', 'test')


def design():
    ready = builder_ready_scenes()
    priority = ['BI_C_LEFT_BOTTOM_CORNER', 'BI_C_RIGHT_BOTTOM_CORNER',
        'BI_C_THREE_MISSING_BOTTOM_LEFT', 'BI_C_THREE_MISSING_BOTTOM_RIGHT',
        'BI_C_FOUR_CORNERS', 'BI_D_DENSITY_VERY_HIGH', 'BI_A02_RIGID_BOARD',
        'BI_B_WALL_04CM', 'BI_B_WALL_NOWALL', 'BI_E_PVC_INDEPENDENT_PROXY',
        'BI_E_PVC_OVERLAP_PROXY', 'BI_D_THICKNESS_HIGH', 'BI_G_DOOR_ORDINARY']
    scenes = priority + [s for s in ready if s not in priority]
    assert len(scenes) == len(set(scenes)) == 53
    configs = []
    for draw in range(4):
        for scene in scenes:
            source = ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs'/(scene+'.json')
            asset = copy.deepcopy(read(source)); spec = asset['scene_config']
            kind = spec['geometry']['kind']
            if kind == 'empty' and draw:
                continue  # Empty space has no randomized obstacle properties.
            changes = {}
            if kind == 'rigid_board':
                spec['wall'] = dict(initial_gap_m=0., width_m=(1.14,1.18,1.22,1.26)[draw],
                    height_m=2., thickness_m=.04, center_y_m=0., bottom_z_m=0., fixed=True)
                changes['wall.width_m'] = spec['wall']['width_m']
            elif kind != 'empty':
                field, multiplier = (('density_kg_m3',.96),('density_kg_m3',1.04),
                    ('damping',1.08),('thickness_m',1.05))[draw]
                spec['physics'][field] *= multiplier
                # Override-specific physical values must change as well.
                for sheet in spec.get('sheets', []):
                    if field in sheet:
                        sheet[field] *= multiplier
                changes['physics.'+field] = spec['physics'][field]
            effective = copy.deepcopy(spec); effective['geometry']['center_x_m'] = 5.4
            top = effective['topology']
            if top.get('suspension') in ('MULTI_RINGS','WHOLE_RAIL'):
                top.setdefault('rail_limit_m', .3)
            physical = {k:effective[k] for k in ('geometry','physics','topology','sheets','wall','door') if k in effective}
            group = canonical(physical)
            identity = 'COVERAGE17_'+scene+'_'+group[:12]
            spec['physical_config_id'] = asset['physical_config_id'] = identity
            asset['sim5090_v3_randomization'] = dict(schema='SIM5090_COVERAGE_PHYSICAL_DRAW_V1',
                source_scene_spec=str(source.relative_to(ROOT)), source_scene_spec_sha256=sha(source),
                actual_physical_changes=changes, physical_configuration_group_sha256=group,
                initial_condition_seed_is_not_internal_physx_rng=True,
                simulation_position_error_not_a_real_visual_error_model=True,
                physics_validation_status='NOT_YET_EXECUTED')
            path = FOLDER/'configs'/(identity+'.json')
            if path.exists() and read(path) != asset:
                raise ValueError('Registered configuration bytes changed')
            if not path.exists(): write(path, asset)
            configs.append(dict(scene_id=scene, draw=draw, frozen_split=ROLES[draw],
                matched_family_id='coverage17_physical_draw_'+str(draw),
                physical_config_id=identity, physical_configuration_group_sha256=group,
                config_path=str(path.relative_to(ROOT)), config_sha256=sha(path)))
    # First cover every scene, then repeat IC, then the next independent draw.
    jobs = [dict(c, seed=seed) for draw in range(4) for seed in (31,32)
        for c in configs if c['draw'] == draw]
    return configs, jobs


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    lock = (FOLDER/'orchestration.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    configs, jobs = design()
    old = read(OUT/'queues/v4_12_forward_stance_remaining42/state.json')
    params = old['execution_parameters']
    sources = {str(p.relative_to(ROOT)):sha(p) for p in [__import__('pathlib').Path(__file__).resolve(),
        HERE/'run_sim5090_recorded_queue_v4.py', HERE/'sim5090_g1_natural_recorded_v4.py',
        HERE/'sim5090_native_parameter_readback_v4.py', HERE/'sim5090_scene_recording_v2.py',
        HERE/'run_sim5090_extended_followups.py', HERE/'sim5090_natural_candidate_extended.py',
        HERE/'audit_sim5090_natural_candidate_extended.py', HERE/'bimanual_dynamic_scene_builder.py',
        HERE/'physics_scene_builder.py', ROOT/'external_inputs/falcon/g1_29dof.onnx']}
    resume = shlex.join([sys.executable, str(__import__('pathlib').Path(__file__).resolve())])
    budget=FOLDER/'budget_registration_v1.json'
    base=read(budget)
    if base['jobs'] != jobs:raise ValueError('Base registered jobs changed')
    revision=dict(schema='SIM5090_COVERAGE_EXECUTION_REVISION_V2',base_budget_sha256=sha(budget),
        source_sha256=sources,exact_resume_command=resume,legacy_ledgers_reset=False,
        additional_launch_budget=0,maximum_total_main_launches=base['maximum_new_main_launches'],
        maximum_total_candidate_launches=base['maximum_new_candidate_launches'],
        reason='Correct Native collider query: Isaac CuboidCfg uses child geometry/mesh collider; same unchanged motion and physics safety.',
        prior_revision_preserved=True)
    revision_path=FOLDER/'execution_revision_v2.json'
    if revision_path.exists() and read(revision_path)!=revision:raise ValueError('Execution revision changed')
    if not revision_path.exists():write(revision_path,revision)
    path=FOLDER/'state.json'; completed=read(path).get('completed',[]) if path.exists() else []
    def save(status, **extra):
        done={(r['physical_config_id'],r['seed']) for r in completed}
        write(path,dict(schema='SIM5090_COVERAGE_MEMORY_EXECUTION_V1',time_utc=datetime.now(timezone.utc).isoformat(),
            status=status,budget_sha256=sha(budget),completed=completed,
            remaining=[j for j in jobs if (j['physical_config_id'],j['seed']) not in done],
            exact_resume_command=resume,execution_revision_sha256=sha(revision_path),research_complete=False,**extra))
        print(status,extra,flush=True)
    environment=runtime_environment()
    for index,job in enumerate(jobs):
        if any(r['physical_config_id']==job['physical_config_id'] and r['seed']==job['seed'] for r in completed):continue
        if shutil.disk_usage(ROOT).free < 80*1024**3:save('GLOBAL_DISK_RESOURCE_STOP');return
        if any(sha(ROOT/n)!=h for n,h in sources.items()):save('PINNED_SOURCE_CHANGED');return
        if sha(ROOT/job['config_path'])!=job['config_sha256']:save('CONFIG_BYTES_CHANGED');return
        failed=next((r for r in completed if r['physical_config_id']==job['physical_config_id'] and
            r.get('main_status')!='V4_MOTION_DIAGNOSTIC_PASS'),None)
        if failed:
            completed.append(dict(job,main_status='ISOLATED_IDENTICAL_FAILED_CONFIGURATION',reason=failed.get('hard_stop') or failed.get('main_status')))
            save('ISOLATED_FAILED_REPEAT_CONTINUING_OTHER_SCENES');continue
        name=f'v4_17_cover_{index:03d}_{job["scene_id"].lower()}_s{job["seed"]}'
        argv=[sys.executable,'-u',str(HERE/'run_sim5090_recorded_queue_v4.py'),'--queue-name',name,
            '--scenes',job['scene_id'],'--seeds',str(job['seed']),'--max-jobs','1']
        for key,value in params.items():
            if key=='scene_config' or value is None or value is False:continue
            argv.append('--'+key.replace('_','-'))
            if value is not True:argv.append(str(value))
        argv+=['--scene-config',str(ROOT/job['config_path']),'--timeout-s','1100']
        video_done=any(r['scene_id']==job['scene_id'] and r.get('video_status')=='PASS' for r in completed)
        if not video_done:argv+=['--capture-v4-video','--video-wall-limit-s','900']
        queue=OUT/'queues'/name/'state.json'
        result=read(queue) if queue.exists() else {}
        if queue.exists() and result.get('status')!='QUEUE_COMPLETE':
            save('EXECUTOR_RECOVERY_REQUIRED',job=job,reason='Preserve existing incomplete queue; do not duplicate actual launch');return
        if not queue.exists():
            save('RUNNING_ACTUAL_COVERAGE_PHYSICS',job=job,command=shlex.join(argv))
            with (FOLDER/(name+'.log')).open('a') as log:
                code=subprocess.run(argv,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT).returncode
            result=read(queue) if queue.exists() else {}
            if result.get('status')!='QUEUE_COMPLETE':save('EXECUTOR_RECOVERY_REQUIRED',job=job,return_code=code);return
        else:
            save('ADOPTING_ACTUAL_COMPLETED_PRE_REVISION_QUEUE',job=job,queue_sha256=sha(queue))
        attempt=result['completed'][0]
        if attempt.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT':save('GLOBAL_RESOURCE_STOP',job=job);return
        child_name=name+'_outcomes';child_path=OUT/'continuations'/child_name/'state.json'
        if attempt.get('status')=='V4_MOTION_DIAGNOSTIC_PASS' and not attempt.get('hard_stop'):
            summary=read(ROOT/attempt['raw_path']/'summary.json')
            spec=read(ROOT/attempt['raw_path']/'effective_scene.json')['asset']['scene_config']
            contact=all(v>=100 for v in summary.get('cloth_interaction_candidate_samples_each_hand',[0,0]))
            if spec.get('wall') or spec['geometry']['kind']=='empty' or contact:
                command=[sys.executable,'-u',str(HERE/'run_sim5090_extended_followups.py'),
                    '--source-queue',name,'--queue-name',child_name,'--scenes',job['scene_id'],'--max-new-launches','2']
                save('RUNNING_ACTUAL_LEFT_RIGHT_OUTCOMES',job=job,command=shlex.join(command))
                with (FOLDER/(name+'.outcomes.log')).open('a') as log:
                    subprocess.run(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
                if child_path.exists():
                    child=read(child_path)
                    if child.get('status')=='GLOBAL_RESOURCE_STOP':save('GLOBAL_RESOURCE_STOP',job=job);return
                    supplement_wall(child,child_name)
        completed.append(dict(job,main_queue=name,main_status=attempt.get('status'),
            main_physics_steps=attempt.get('physics_steps'),hard_stop=attempt.get('hard_stop'),
            raw_path=attempt.get('raw_path'),video_status=(attempt.get('video') or {}).get('status'),
            child_state=str(child_path.relative_to(ROOT)) if child_path.exists() else None))
        save('ACTUAL_COVERAGE_RESULT_RECORDED',job=job)
        subprocess.run([sys.executable,str(HERE/'checkpoint_sim5090_v3_progress.py')],cwd=ROOT,env=environment)
    save('COVERAGE_STAGE1_RETURNED_RESEARCH_NOT_COMPLETE')


if __name__=='__main__':
    main()

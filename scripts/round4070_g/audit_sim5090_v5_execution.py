"""Read-only process/source/data audit, plus an exact executable experiment index."""
import argparse
import ast
import csv
import json
from pathlib import Path
import re
import subprocess
from datetime import datetime,timezone
import numpy as np
import psutil
from run_sim5090_v1 import ROOT,read,sha,write
from sim5090_v5_readiness import readiness

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v5'
HERE=ROOT/'scripts/round4070_g'
PY='/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python'


def source(name,functions):
    p=HERE/name;tree=ast.parse(p.read_text());locations={}
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in functions:locations[node.name]=node.lineno
    return dict(path=str(p.relative_to(ROOT)),sha256=sha(p),locations=locations)


def snapshot(destination):
    destination.mkdir(parents=True,exist_ok=True);manifest=read(OUT/'campaign_manifest.json');state=read(OUT/'state.json')
    data=read(OUT/'dataset_state.json');completed=state['completed'];live=[]
    names={'sim5090_g1_natural_v5.py','sim5090_video_replay_natural_v5.py','run_sim5090_v5_campaign.py'}
    for p in psutil.process_iter(['pid','cmdline','status','create_time']):
        try:
            if any(Path(arg).name in names for arg in p.info['cmdline'] or []):
                live.append(dict(pid=p.pid,status=p.status(),command=p.info['cmdline'],cgroup=Path(f'/proc/{p.pid}/cgroup').read_text().strip()))
        except (psutil.Error,FileNotFoundError):continue
    def command(argv):return subprocess.run(argv,capture_output=True,text=True).stdout.strip()
    raw_clocks=[];scenes={};actual_steps=0
    for task in manifest['tasks']:
        run=OUT/'raw'/task['task_id']
        if not run.exists():continue
        summary=read(run/'summary.json') if (run/'summary.json').exists() else {}
        rows=scenes.setdefault(task['scene_id'],[]);rows.append((task,run,summary))
        actual_steps+=int(summary.get('actual_physics_steps',0) or 0)
        if (run/'synchronized_cloth_diagnostic.npz').exists():
            with np.load(run/'synchronized_cloth_diagnostic.npz') as c,np.load(run/'synchronized_bilateral_diagnostic.npz') as a:
                steps=c['step'];ticks=a['step'];gaps=np.diff(steps)
                boundary=next((e['control_step'] for e in summary.get('motion_phase_events',[]) if e['phase']=='STABILIZE'),None)
                paired=np.isin(steps,ticks)
                terminal=(run/'terminal_native_body_state.npz')
                if terminal.exists():
                    with np.load(terminal) as f:
                        if abs(float(f['physics_time_s'][0])-float(a['physics_time_s'][-1])-.005)<1e-7:
                            paired|=steps==ticks[-1]+1
                raw_clocks.append(dict(task_id=task['task_id'],scene_id=task['scene_id'],samples=len(steps),
                    stride_set=','.join(map(str,np.unique(gaps))),maximum_gap_s=float(gaps.max()*.005),
                    every_cloth_tick_exactly_paired=bool(paired.all()),
                    interaction_200hz=bool(boundary is not None and np.all(gaps[steps[:-1]>=boundary]==1)),
                    not_uniform_200hz_during_approach=True,penetration_not_evaluated_by_clock_audit=True))
    with (destination/'RAW_CLOCK_AUDIT.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(raw_clocks[0]) if raw_clocks else ['task_id']);w.writeheader();w.writerows(raw_clocks)
    with (OUT/'SCENE56_STATUS.csv').open() as f:base=list(csv.DictReader(f))
    table=[]
    for row in base:
        sid=row['scene_id'];actual=scenes.get(sid,[])
        valid=[r for r in completed if r['scene_id']==sid and r['status']=='REFERENCE_AUDITED' and not r.get('protocol_retired_from_current_cohort') and r.get('early_probe_s') is None and not r.get('decision_mode') and r.get('protocol_revision')==manifest['protocol']['id']]
        table.append(dict(scene_id=sid,builder=row['builder_status'],asset_missing=sid in ('BI_E_REAL_CLOTH','BI_E_REAL_MESH','BI_E_REAL_PVC'),
            registered_nominal_configs=len({t['physical_config_id'] for t in manifest['tasks'] if t['scene_id']==sid}),
            actual_launched=len(actual),actual_native_usd_reopen=sum((r/'native_usd_reopen.json').exists() for _,r,_ in actual),
            native_physics_readback=sum((r/'native_physics_parameter_readback.json').exists() for _,r,_ in actual),
            interaction_evidence_runs=sum(bool(any(s.get('cloth_interaction_candidate_samples_each_hand') or [])) or bool(s.get('rigid_hand_contact_observed')) for _,_,s in actual),
            actual_candidate_side_probe=sum(any(e['phase']=='SIDE_PROBE' for e in s.get('motion_phase_events',[])) for _,_,s in actual),
            independently_valid_reference_sides=len(valid),P=sum(r['side_label']==1 for r in valid),B=sum(r['side_label']==0 for r in valid),
            full_supervised_episodes=sum(e['scene_id']==sid for e in read(ROOT/data['cohort'])['episodes']),
            completed_reference_navigation=sum(s.get('pointgoal_completed') is True for _,_,s in actual),
            closed_loop_model_navigation=sum(s.get('actual_decision_mode')=='model' and s.get('pointgoal_completed') is True for _,_,s in actual),
            failure_reasons=';'.join(sorted({str(s['hard_stop']) for _,_,s in actual if s.get('hard_stop')})),
            loading_is_not_physics_valid=True))
    with (destination/'SCENE56_EXECUTION_LEVELS.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    partial=read(ROOT/data['cohort']).get('partial',[])
    result=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),git_head=command(['git','rev-parse','HEAD']),
        git_status=command(['git','status','--short']).splitlines(),live_processes=live,
        service=command(['systemctl','--user','show','sim5090-natural-v5.service','-p','MainPID','-p','ActiveState','-p','UnitFileState','-p','ControlGroup']),
        linger=command(['loginctl','show-user','ivy','-p','Linger']),state_status=state['status'],heartbeat_utc=state['heartbeat_utc'],
        current_task=state.get('current_task'),completed_runs=len(completed),remaining_tasks=len(manifest['tasks'])-len(completed),
        actual_completed_physx_steps=actual_steps,raw_runs=len({r for rows in scenes.values() for _,r,_ in rows}),
        actual_scene_count=len(scenes),supervised_episodes=data['episodes'],partial_histories=len(partial),
        historical_nonretired_valid_reference_sides=sum(r['status']=='REFERENCE_AUDITED' and not r.get('protocol_retired_from_current_cohort') for r in completed),
        current_protocol_valid_reference_sides=sum(r['status']=='REFERENCE_AUDITED' and not r.get('protocol_retired_from_current_cohort') and r.get('protocol_revision')==manifest['protocol']['id'] for r in completed),
        formal_fits=len(list((OUT/'learning').glob('formal*/**/result.json'))) if (OUT/'learning').exists() else 0,
        real_Y_now_runs=sum(r.get('early_probe_s') is not None for r in completed),
        sources_changed_since_registration=[n for n,h in manifest['sources'].items() if sha(ROOT/n)!=h],
        readiness=readiness(completed),registered_not_executed=dict(nominal_configs=209,physical_groups=189,matched_families=154),
        budget_increments=manifest.get('budget_increments'),old_ledgers_reset=False,
        source_locations=[source('sim5090_predictive_memory.py',['PredictiveMemoryNetwork','encode','marginal_loss','response_targets']),
            source('sim5090_predictive_memory_v5.py',['StageMemory','attend','step','PhasePredictiveMemory','planned_response_mask']),
            source('train_sim5090_v5_formal.py',['load_data','make_model','forward','normalizer','main']),
            source('sim5090_v5_mechanisms.py',['fit_free_response','ResidualInputMemory','prefix_similarity','consistency_loss']),
            source('sim5090_v5_e1_online.py',['FrozenE1Online','observe','select_candidate']),
            source('sim5090_v5_early_branches.py',['register_early','verify_common_prefix','register_online']),
            source('calibrate_sim5090_v5_episode_risk.py',['episode_decision','calibrate','evaluate']),
            source('train_sim5090_v5_now_value.py',['main'])])
    if state.get('current_task'):
        path=OUT/'logs'/(state['current_task']['task_id']+'.log')
        if path.exists():
            text=path.read_text(errors='replace');ticks=re.findall(r'G1_DIAGNOSTIC_STEP (\d+) time=([\d.]+)',text)
            result['latest_actual_worker_tick']=dict(step=int(ticks[-1][0]),simulation_s=float(ticks[-1][1]),log_mtime=path.stat().st_mtime) if ticks else None
    write(destination/'ACTUAL_EXECUTION_SNAPSHOT.json',result)
    experiments=[]
    formal=f'{PY} scripts/round4070_g/train_sim5090_v5_formal.py --cohort outputs/round4070_comprehensive_traversability/sim5090_v5/learning/formal120_v1/cohort.json --run outputs/round4070_comprehensive_traversability/sim5090_v5/learning/formal120_v1'
    mapping={'A1':'SINGLE_FRAME / R1_M1','A2':'CAUSAL_MEAN_STD_TREND / R1_M1','A3':'CONCAT_GRU / R1_M1',
        'A4':'JOINT_TIME_SHUFFLE / R1_M1','A5':'PER_FRAME_RESET_GRU / R1_M1','A6':'REPOSITION_RESET / R1_M1',
        'A7':'R1_M1 / R2_M','A8':'R1_M1 / R2_P','A9':'R2_M / R2_P / R2',
        'A10':'LEFT_ONLY / RIGHT_ONLY / BOTH_NO_BODY / R1_M1','A11':'A11_INTERACTION_RESIDUAL / R1_M1',
        'A12':'A12_MATCHED_HISTORY / R1_M1','A13':'fixed_budget / fixed_probability / actual_Y_now_R3',
        'R1':'R1_M1','R2-M':'R2_M','R2-P':'R2_P','R2':'R2','R3':'offline_Y_ref_R3 + actual_Y_now_R3',
        'M0':'FrozenE1Online','M1':'R1_M1','M2':'M2','M3':'M3','M4':'M4','M5':'M5','M6':'M6'}
    for name,models in mapping.items():
        command_line=formal;entry='train_sim5090_v5_formal.py';dependency='>=120 valid paired episodes; P/B>=30, >=20 physical groups, >=6 scene families, independent Train/Val/Cal/Test'
        if name in ('A13','R3'):
            entry='train_sim5090_v5_now_value.py';command_line=f'{PY} scripts/round4070_g/{entry} --cohort outputs/round4070_comprehensive_traversability/sim5090_v5/learning/actual_now_v1/cohort.json --now-run outputs/round4070_comprehensive_traversability/sim5090_v5/learning/actual_now_v1 --run outputs/round4070_comprehensive_traversability/sim5090_v5/learning/actual_now_r3_v1'
            dependency='Actual replay-verified Y_now, two release times, >=6 Train families with both classes in every OOF fitting fold; independent Cal/Test'
        if name=='M0':
            entry='sim5090_g1_natural_v5.py';command_line=f'{PY} scripts/round4070_g/sim5090_v5_control.py recover'
            dependency='Readiness gate + four full-reference scenes; same serial queue appends eight bounded E1 development runs'
        if name=='A11':dependency+='; real Train EMPTY free-response history'
        if name=='A12':dependency+='; real matched Train wall/no-wall pairs and Train same-config repeats'
        experiments.append(dict(experiment=name,models=models,status='SMOKE_PASSED' if name in ('A3','A4','A5','A6','A7','A8','A9','A11','A12','R1','R2-M','R2-P','R2','M0','M1','M2','M3') else 'IMPLEMENTED',
            formal_status='WAITING_FOR_DATA',entry='scripts/round4070_g/'+entry,data_dependency=dependency,
            command=command_line,initializations=1 if name=='M0' else 5,output='outputs/round4070_comprehensive_traversability/sim5090_v5/learning',
            automatic_trigger='sim5090_v5_stage_hooks.advance',formal_completed=0,
            smoke_is_not_scientific_confirmation=True))
    experiments.append(dict(experiment='POST_NEARFIELD_VISUAL_RECHECK',models='',status='NOT_IMPLEMENTED',formal_status='TECHNICALLY_BLOCKED',
        entry='',data_dependency='Actual visual perception integration; native safety geometry cannot substitute for vision',command='',initializations=0,output='',automatic_trigger=False,formal_completed=0,smoke_is_not_scientific_confirmation=True))
    with (destination/'EXECUTABLE_EXPERIMENT_INDEX.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(experiments[0]));w.writeheader();w.writerows(experiments)
    print(json.dumps({k:result[k] for k in ('timestamp_utc','state_status','completed_runs','remaining_tasks','actual_completed_physx_steps','actual_scene_count','supervised_episodes','formal_fits','sources_changed_since_registration')},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();snapshot(a.output)

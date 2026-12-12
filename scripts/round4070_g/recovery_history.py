"""Export the tracked validation timing evidence and locate missing files without training."""
import argparse
import csv
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from recovery_launcher import SOURCES, REL, LIB

A=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/experiment_a'
HIST=Path('/home/ivy/curtein/round4070-g-5090')
QUEUE=REL/'sim5090_skills_v1/ordinary_skills_queue'
SNAP=A/'R2M_FINAL_DEVELOPMENT/ACTUAL_SNAPSHOT.json'


def build():
    paths={}
    clocks=[]
    def add(path,group,expected=None):
        key=str(path).replace(chr(92),'/')
        if not key.startswith('/'):key=HIST.as_posix()+'/'+key
        row=paths.setdefault(key,dict(group=group,sha256=None))
        if expected is not None:
            assert row['sha256'] in (None,expected)
            row['sha256']=expected
    add('external_inputs/falcon/g1_29dof.onnx','actor','8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0')
    add(LIB,'native')
    add('external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd','native')
    with (A/'infrastructure_closure_20261211/ENGINEERING_RUN_ACCOUNTING.csv').open() as f:
        ledger={x['run']:x for x in csv.DictReader(f)}
    for scene,name in SOURCES.items():
        add(QUEUE/name/'run_config.json',scene)
        if name in ledger:add(QUEUE/name/'summary.json',scene,ledger[name]['summary_sha256'])
    for row in read(A/'final_targeted_resolution_20261211/ACTUAL_RESULT_SNAPSHOT.json')['matched_runs']:
        if row['repeat']!=1 or row['condition']=='C_NO_WALL':continue
        for f in ('run_config.json','core_initial_rigid_clearance.json','standing_trace.npz',
                  'ordinary_skill_result.json','core_trial_result.json','legal_proprio_200hz/index.json'):
            add(QUEUE/row['run']/f,'matched audit')
    for row in read(SNAP)['online']['rows']:
        if not row['id'].startswith('expa_r5_validation_') or row['scene'] not in ('S3','S4','S5','S6'):continue
        timing=row.get('control_timing')
        if not timing:continue
        c=row['checkpoint']
        ckpt=Path(c['checkpoint'])
        add(ckpt,'development only',c['checkpoint_sha256'])
        for f in ('frozen_training_manifest.json','results.json'):add(ckpt.parent.parent/f,'development only')
        for src in row['return_audit']['sources']:add(src['path'],'archived original',src['sha256'])
        for f in ('online_decision_trace.json','r5_actual_online_inputs.npz','run_config.json',
                  'core_trial_result.json','ordinary_commands.json','proprio_200hz/index.json'):
            add(Path(row['run'])/f,'development timing')
        clocks.append(dict(id=row['id'],decision=row['decision'],scene=row['scene'],
            elapsed_to_commit_s=row['elapsed_decision_s'],control_timing=timing,
            inference_ms_p95=row['inference_ms_p95'],checkpoint=c))
    return dict(root=HIST.as_posix(),snapshot_sha256=sha(SNAP),validation=clocks,files=paths,
        unavailable='null hash means absent in the tracked archive. Resolve actual references and hashes with recovery_manifest.py on the original host.')


def export_probability(root,out):
    # No inference, no retrospective labels, no use by control.
    with out.open('x',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['run','t','p_block','phase','block_persistence','commit_t','stop_command_t','stopped_t'])
        for row in build()['validation']:
            base=root/QUEUE/row['id']
            path=base/'online_decision_trace.json'
            if not path.exists():continue
            timing=row['control_timing']
            for x in read(path)['trace']:
                writer.writerow([row['id'],x['simulation_time_s'],x['p_block'],x['phase'],x.get('block_persistence'),
                    timing['t_committed_decision'],timing['t_stop_advance_command'],timing['t_actual_advance_stopped']])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--historical',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=build()
    write(a.output,data)
    print('validation with clocks',len(data['validation']),'paths',len(data['files']))
    if a.historical:export_probability(a.historical,a.output.with_suffix('.csv'))

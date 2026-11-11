"""Verify the existing 10mm bilateral return gate before any candidate action."""
from pathlib import Path
import shutil

import numpy as np

from run_sim5090_v1 import read,sha,write


def evaluate(run):
    path = run/'synchronized_bilateral_diagnostic.npz'
    steps_path = run/'steps.json'
    phases = read(steps_path)
    with np.load(path,allow_pickle=False) as raw:
        hands,steps = raw['hand_pos'],raw['step']
    entry = np.flatnonzero(steps*.005>=7.)
    hold = [i for i,s in enumerate(phases[:len(hands)]) if s['phase']=='retract_return_hold']
    errors = np.linalg.norm(hands[hold[-1]]-hands[entry[0]],axis=1).tolist() if len(entry) and hold else None
    passed = bool(errors is not None and all(np.isfinite(errors)) and max(errors)<=.01
        and any(s['phase']=='post_retract_stand' for s in phases))
    return dict(id='SIM5090_PRE_FOLLOWUP_RETRACT_GATE_V1',passed=passed,
        retract_error_each_hand_m=errors,unchanged_return_limit_m=.01,
        entry_record_index=int(entry[0]) if len(entry) else None,
        return_hold_record_index=hold[-1] if hold else None,
        raw_probe_sha256=sha(path),steps_sha256=sha(steps_path),source_sha256=sha(__file__),
        scope='Same 7s probe-entry and last retract_return_hold FK criterion as the '
            'existing worker, evaluated before the first candidate physics step.')


def guarded_execute(execute,sim,robot,adapter,args,run_root,last_target,**kwargs):
    root = Path(run_root)
    shutil.copyfile(__file__,root/'source_snapshot'/Path(__file__).name)
    result = evaluate(root)
    write(root/'pre_followup_gate_v1.json',result)
    if not result['passed']:
        print('PRE_FOLLOWUP_RETRACT_FAILED',result['retract_error_each_hand_m'],flush=True)
        return dict(status='TECHNICAL_FAILURE',hard_stop='PRE_FOLLOWUP_RETRACT_FAILED')
    return execute(sim,robot,adapter,args,run_root,last_target,**kwargs)

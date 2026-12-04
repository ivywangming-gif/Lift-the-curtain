"""Hash-bound A2/R3 deployment. All inputs are present or past observations."""
import json,hashlib
from pathlib import Path
import numpy as np


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind(runtime):
    spec=runtime.spec
    if spec.get('sequential_policy_revision')!='EXPA_R4_A2_V1':return
    path=Path(spec['sequential_policy_path'])
    if digest(path)!=spec['sequential_policy_sha256']:raise ValueError('A2_POLICY_CHANGED')
    policy=json.loads(path.read_text());chosen=policy['selected'][runtime.display_name]
    if chosen['checkpoint_sha256']!=spec['checkpoint_sha256']:raise ValueError('A2_CHECKPOINT_BINDING')
    runtime.minimum_decision_s=float(chosen['minimum_decision_s'])
    runtime.block_threshold=float(chosen['block_probability_threshold'])
    runtime.early_pass_threshold=float(chosen['early_pass_probability_threshold'])
    runtime.early_pass_enabled=bool(chosen['early_pass_enabled'])
    runtime.persistence_updates=int(policy['persistence_updates'])
    runtime.r3_value=None
    if runtime.display_name=='R3':
        vp=Path(spec['R3_value_path'])
        if digest(vp)!=chosen['R3_value_sha256']:raise ValueError('R3_VALUE_CHANGED')
        value=json.loads(vp.read_text())
        if value['source_checkpoint_sha256']!=spec['checkpoint_sha256']:raise ValueError('R3_BASE_CHECKPOINT_BINDING')
        runtime.r3_value=np.asarray(value['weights'],dtype=float)
    runtime.control_contract.update(early_pass_enabled=runtime.early_pass_enabled,
        early_pass_probability_threshold=runtime.early_pass_threshold,
        block_probability_threshold=runtime.block_threshold,minimum_decision_s=runtime.minimum_decision_s,
        sequential_policy_sha256=spec['sequential_policy_sha256'],
        risk_below5_percent_certified=chosen['risk_below5_percent_certified'],
        calibration_false_pass_upper95_config_level=chosen['false_pass_upper95_config_level'],
        R3_value_enabled=runtime.r3_value is not None)


def decide(runtime,p,values,phase,t):
    if runtime.spec.get('sequential_policy_revision')!='EXPA_R4_A2_V1':return None
    elapsed=float(t-runtime.phase_start_s);value=None
    allowed=elapsed>=runtime.minimum_decision_s and phase=='ADVANCE'
    if p is None:return None
    if runtime.r3_value is not None:
        q=np.clip(p,1e-6,1-1e-6)
        ids=[i for i,n in enumerate(runtime.names)if n.endswith('/reference_progress/x')]
        ref=float(np.mean(values[ids]))if ids else 0.
        features=np.asarray([q,-q*np.log(q)-(1-q)*np.log(1-q),elapsed,ref,1.])
        value=float(features@runtime.r3_value)
        allowed=allowed and value<=0
    # Recompute persistence from the calibrated causal decision boundary.
    prior=runtime.records[-1]if runtime.records else {}
    br=int(prior.get('block_persistence',0))
    runtime.block_run=br+1 if allowed and runtime.early_block_enabled and p<=runtime.block_threshold else 0
    runtime.pass_run=runtime.pass_run+1 if allowed and runtime.early_pass_enabled and p>=runtime.early_pass_threshold else 0
    if runtime.block_run>=runtime.persistence_updates:runtime._commit('BLOCKED','EARLY_BLOCKED_THRESHOLD',t,dict(continuation_value=value))
    if runtime.pass_run>=runtime.persistence_updates:runtime._commit('PASSABLE','EARLY_PASSABLE_CALIBRATED',t,dict(probability=p,continuation_value=value))
    return dict(continuation_value=value,early_pass_persistence=runtime.pass_run,minimum_decision_s=runtime.minimum_decision_s)

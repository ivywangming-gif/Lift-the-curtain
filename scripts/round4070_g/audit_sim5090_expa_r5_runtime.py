"""Check online feature parity against actual recorded 200Hz physics and HOLD stop."""
import json
from pathlib import Path
import numpy as np
import torch
from run_sim5090_expa_r5 import D,BASE,read,write,METHODS,catalog
from sim5090_core_v4_dataset import load_chunks
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_expa_r5_online import R5OnlineRuntime
from sim5090_expa_r5_models import make_model
from sim5090_falcon_foundation import ArmKinematics

def main():
    torch.set_num_threads(2)
    item=next(i for i in catalog() if i['scene_family']=='S1' and i['method']=='REFERENCE')
    run=Path(item['run']);protocol=read(item['protocol']);config=read(run/'run_config.json')
    bank=read(config['foundation_bank']);kin=ArmKinematics(bank['urdf'])
    e=next(x for x in read(D/'REFERENCE_EVIDENCE.json')['references'] if x['id']==item['id'])
    with np.load(e['history']['observations_path']) as z:
        names=z['feature_names'].tolist();groups=z['feature_groups'].tolist();expected=z['observations'];times=z['timestamps']
    index,raw,_=load_chunks(run,'legal_proprio_200hz')
    stream=CausalFeatureStream(names,groups,index['joint_names'],kin,protocol);actual=[];actual_times=[]
    for at in range(len(raw['time'])):
        row={k:v[at] for k,v in raw.items()};x=stream.observe(row)
        if x is not None:actual.append(x);actual_times.append(float(row['time']))
    actual=np.asarray(actual);matches=actual.shape==expected.shape and np.array_equal(actual,expected) and np.array_equal(actual_times,times)
    if not matches:raise ValueError('ACTUAL_200HZ_FEATURE_STREAM_DIFFERS_FROM_TRAINING_EXPORT')
    fits=read(D/'bootstrap_training/results.json')['selected'];checks=[]
    # Synthetic full-range test checks implementation only, never scored as
    # a real long-history generalization or physics result.
    for f in fits:
        z=torch.load(f['checkpoint'],map_location='cpu',weights_only=True)
        model=make_model(f['method'],names,groups,z['mean'],z['std'],False);model.load_state_dict(z['model']);model.eval()
        x=torch.tensor(np.resize(expected,(127,len(names))),dtype=torch.float32);state=None;online=[]
        with torch.inference_mode():
            offline=model(x[None],torch.tensor([127]))['logit'][0]
            for at in range(127):
                out,state=model.step(x[at:at+1][None],state);online.append(out['logit'][0,-1])
            error=float((torch.stack(online)-offline).abs().max())
        if error>2e-4:raise ValueError('FULL_RANGE_CAUSAL_STREAM_PARITY')
        checks.append(dict(method=f['method'],seed=f['seed'],frames=127,synthetic_implementation_check=True,max_logit_error=error))
    # Exercise the actual latch implementation at HOLD and rule out early P.
    class Encoder:
        def observe(self,row):return expected[0].copy()
    class Model:
        def __init__(self,p):self.p=p
        def step(self,x,state):return {'p_trav':torch.tensor([[self.p]])},state
    def runtime(p):
        r=object.__new__(R5OnlineRuntime);r.torch=torch;r.encoder=Encoder();r.input_records=[];r.phase_start_s=0.
        r.model=Model(p);r.hidden=None;r.timings_ms=[];r.minimum_decision_s=.5;r.early_block_enabled=True
        r.block_threshold=.1;r.block_run=0;r.persistence_updates=3;r.committed=None;r.records=[];r.display_name='R5_CONTRACT_CHECK'
        r.spec={'decision_source_schema':'EXPERIMENT_A_V1'};return r
    block=runtime(.01);pas=runtime(.99)
    for t in (.6,.65,.70):
        row=dict(time=t,phase='HOLD',step=round(t/.005));block.observe(row);pas.observe(row)
    if block.committed['decision']!='BLOCKED' or block.committed['decision_source']!='EARLY_EVIDENCE_BLOCKED' or pas.committed is not None:raise ValueError('HOLD_OR_NO_EARLY_PASS_CONTRACT')
    write(D/'ACTUAL_RUNTIME_AUDIT.json',dict(actual_episode=item['id'],actual_feature_samples=len(actual),channels=len(names),
        bit_exact_200Hz_to_20Hz_training_online_features=bool(matches),full_range_checks=checks,
        HOLD_actual_latch_check=block.committed,no_early_PASS_check=pas.committed is None,
        synthetic_tests_are_not_online_physics_results=True))
    print(json.dumps(dict(actual_feature_parity=matches,actual_samples=len(actual),full_range_fits=len(checks),hold_stop=True,no_early_pass=True)))

if __name__=='__main__':main()

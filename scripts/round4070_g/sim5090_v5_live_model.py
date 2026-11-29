"""Causal live observer for a frozen actual-Y_now R1 checkpoint.

Machine-generated Calibration evidence is checked here; this is a technical
support gate, not a human approval. Uncalibrated checkpoints cannot release.
Only the first candidate and registered 2/6s looks are covered at present.
"""
import numpy as np
import torch
from run_sim5090_v1 import ROOT,read,sha
from export_sim5090_v4_diagnostic_history import make_observations
from sim5090_natural_v5_policy import EXPLORATION_PHASES
from sim5090_predictive_memory_v5 import PhasePredictiveMemory
from sim5090_predictive_memory import joint_probabilities


class LiveNowModel:
    def __init__(self,registration):
        registration=read(registration)
        checkpoint=ROOT/registration['checkpoint'];calibration=ROOT/registration['calibration']
        if sha(checkpoint)!=registration['checkpoint_sha256'] or sha(calibration)!=registration['calibration_sha256']:
            raise ValueError('Actual-now checkpoint/calibration bytes changed')
        cal=read(calibration)
        if not cal['online_release_supported']:raise ValueError('Episode-level risk support inadequate')
        if cal['frozen_checkpoint_sha256']!=sha(checkpoint):raise ValueError('Calibration bound to different checkpoint')
        self.threshold=cal['threshold'];self.names=registration['feature_names'];self.groups=registration['feature_groups']
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=PhasePredictiveMemory(self.names,self.groups,torch.zeros(len(self.names)),torch.ones(len(self.names)),sample_dt=.05)
        self.model.load_state_dict(saved['model']);self.model.eval();self.state=None;self.initial_root=None
        self.looks=set();self.events=[];self.last_source_step=None;self.start_step=None
        reference=ROOT/registration['selector_checkpoint']
        if sha(reference)!=registration['selector_checkpoint_sha256']:raise ValueError('Y_ref direction selector bytes changed')
        state=torch.load(reference,map_location='cpu',weights_only=True)['model']
        self.selector=PhasePredictiveMemory(self.names,self.groups,response_indices=state['response_indices'].tolist(),sample_dt=.05)
        self.selector.load_state_dict(state);self.selector.eval();self.selector_state=None;self.side_scores=None

    def observe(self,arrays,phase,policy,plane):
        if not arrays['q'] or phase not in EXPLORATION_PHASES:return None
        source_step=int(arrays['step'][-1])
        if self.start_step is None:self.start_step=source_step
        if self.last_source_step==source_step or (source_step-self.start_step)%10:return None
        self.last_source_step=source_step
        raw={k:np.asarray([v[-1]]) for k,v in arrays.items() if v}
        if self.initial_root is None:self.initial_root=raw['root'][0,:3].copy()
        x,names,groups=make_observations(raw,np.array([0]),np.array([phase]),plane)
        for j,axis in enumerate('xyz'):x[0,names.index('root_translation/'+axis)]=raw['root'][0,j]-self.initial_root[j]
        extras=[float(phase==p) for p in EXPLORATION_PHASES]+[1 if policy.side=='left' else -1,policy.y,.005,1.]
        x=torch.from_numpy(np.concatenate((x,np.asarray(extras,dtype=np.float32)[None]),-1))
        if x.shape[1]!=len(self.names):raise ValueError('Live/export feature schema mismatch')
        with torch.no_grad():
            out,self.state=self.model.step(x,self.state)
            reference,self.selector_state=self.selector.step(x,self.selector_state)
        self.side_scores=reference['probabilities'][0,0,:2].numpy().tolist()
        policy.model_side_scores=self.side_scores
        if phase!='SIDE_PROBE' or len(policy.attempted)>1:return None
        now=float(source_step*.005-policy.started)
        look=next((t for t in (2.,6.) if now>=t and t not in self.looks),None)
        if look is None:return None
        self.looks.add(look);p=out['probabilities'][0,0].numpy();index=0 if policy.side=='left' else 1
        release=bool(p[index]>=self.threshold)
        event=dict(source_step=source_step,time_in_side_s=now,registered_look_s=look,
            selected_side=policy.side,probabilities_now=p.tolist(),release_proposal=release,
            final_decision=False,future_fields_used=False)
        self.events.append(event);return 'RESPONSIVE' if release else 'UNCERTAIN'


def attach_reference_selector(registration,formal_run):
    """Automatic Validation-only selection; no Test-based direction tuning."""
    from run_sim5090_v1 import write
    policy=read(registration)
    if policy.get('selector_checkpoint'):return True
    results=list(formal_run.glob('R1_M1_*/result.json'))
    if len(results)!=5:return False
    chosen=min(results,key=lambda p:read(p)['best_validation_loss']);model=chosen.parent/'model.pt'
    policy.update(selector_checkpoint=str(model.relative_to(ROOT)),selector_checkpoint_sha256=sha(model),
        direction_selection='Y_ref current causal history, best Validation loss; equal -> right',
        selector_has_no_early_release_authority=True)
    write(registration,policy);return True

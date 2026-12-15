"""Read-only validation sidecar for the 5090. No branch command or release authority.

Import from this checkout in a separate validation process. The caller supplies
one causal 241-vector at each clock tick, or a legal 200 Hz row and existing FK.
Create a fresh Observer for every episode, including after an interrupted probe.
"""
from pathlib import Path
import json,hashlib,sys
import torch
import numpy as np
from win_policy import Candidate
BASE=Path(__file__).resolve().parent
def get(p):return json.loads((BASE/p).read_text(encoding='utf8'))
class Observer:
    def __init__(self,hz=20,rule='V3',*,joints=None,kinematics=None,protocol=None):
        from sim5090_expa_v2_models import CoreV4Memory
        key={20:'R2M20',50:'R2M50'}[hz]
        identity=get('study/streams/identity.json')[key]
        path=BASE/identity['file'].replace('\\','/')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=identity['sha256']:raise ValueError('checkpoint identity')
        cp=torch.load(path,weights_only=True,map_location='cpu')
        self.names=cp['feature_names']
        assert cp.get('sample_dt',.05)==1/hz and len(self.names)==241
        self.model=CoreV4Memory(self.names,cp['feature_groups'],cp['mean'],cp['std'],memory=True,
                                prediction=False,sample_dt=1/hz)
        self.model.load_state_dict(cp['model']);self.model.eval()
        self.policy=Candidate(get('study/final/policies.json')['at20' if hz==20 else 'at50_analog'][rule])
        self.state=None;self.encoder=None;self.previous=None
        if joints is not None:
            from sim5090_core_v4_online import CausalFeatureStream
            self.encoder=CausalFeatureStream(self.names,cp['feature_groups'],joints,kinematics,
                {'fixed_tip_offsets_m':protocol['fixed_tip_offsets_m']},sample_period_steps=200//hz)

    def observe(self,legal):
        if self.encoder is None:raise ValueError('supply joints, FK and protocol at construction')
        x=self.encoder.observe(legal)
        if x is not None:return self.tick(int(legal['step']),x)

    @torch.inference_mode()
    def tick(self,step,x):
        if self.previous is not None and step-self.previous!=self.policy.stride:raise ValueError('clock gap')
        x=np.asarray(x,dtype=np.float32)
        if x.shape!=(241,) or not np.isfinite(x).all():raise ValueError('schema')
        self.previous=step
        out,self.state=self.model.step(torch.from_numpy(x).reshape(1,1,-1),self.state)
        p=float(out['p_trav'][0,-1])
        c=self.policy.tick(step,p)
        return dict(step=step,score_P=p,shadow_first=dict(c) if c else None,authority=False)

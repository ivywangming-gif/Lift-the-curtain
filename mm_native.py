"""Linux validation sidecar. One instance per exploration, no actuator permissions."""
from pathlib import Path
from collections import deque
import hashlib,json,sys
import numpy as np
import torch
from mm_policy import Binary
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'cpu'),str(ROOT/'source')]
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_falcon_foundation import ArmKinematics
from sim5090_expa_v2_models import CoreV4Memory

def contract():
    cfg=json.loads((ROOT/'R2M_90MM_DECISION_CONTRACT_V1.json').read_bytes())
    expected=cfg.pop('algorithm_sha256')
    digest=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if expected!=digest:raise ValueError('contract integrity')
    for name,sha in cfg['artifacts'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError(name)
    return cfg

def projection(point,normal,world_tips):
    p=np.asarray(point,dtype=float);n=np.asarray(normal,dtype=float)
    if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite(p).all() or not np.isclose(np.linalg.norm(n),1.,atol=1e-5):
        raise ValueError('invalid estimated plane')
    if n[0]<=0:raise ValueError('normal must face along exploration')
    return 1000*((world_tips-p)@n)

class Observer:
    def __init__(self,plane_point,plane_normal,error_bound_mm):
        cfg=contract()
        if not 0<=error_bound_mm<=cfg['space']['max_declared_error_mm']:
            raise ValueError('uncertified plane/FK error budget')
        self.point=np.array(plane_point,dtype=float)
        self.normal=np.array(plane_normal,dtype=float)
        projection(self.point,self.normal,np.zeros((2,3)))
        cp=torch.load(ROOT/cfg['candidate'],map_location='cpu',weights_only=True)
        if cp['feature_names']!=cfg['feature_names'] or cp['sample_dt']!=.05:raise ValueError('schema mismatch')
        self.net=CoreV4Memory(cp['feature_names'],cp['feature_groups'],cp['mean'],cp['std'],
                              memory=True,prediction=False,sample_dt=.05)
        self.net.load_state_dict(cp['model'],strict=True);self.net.eval()
        self.encoder=CausalFeatureStream(cp['feature_names'],cp['feature_groups'],cfg['joint_names'],
            ArmKinematics(ROOT/'source/g1.urdf'),{'fixed_tip_offsets_m':cfg['fixed_tip_offsets_m']},sample_period_steps=10)
        self.policy=Binary(cfg['decision'])
        self.tips=deque(maxlen=5);self.last=None;self.state=None;self.terminal=None

    def _finish(self,f):
        # Never turn a guard-first termination into a model stop command.
        request='STOP_ADVANCE_AND_RETRACT' if f['active'] else 'NO_MODEL_COMMAND'
        self.terminal=dict(**f,request=request,authority=False)
        return dict(self.terminal)

    def finish(self,step,cause):
        if self.terminal:return dict(self.terminal)
        if self.last is None or step not in (self.last,self.last+1):raise ValueError('missing 200 Hz samples')
        return self._finish(self.policy.end(step,cause))

    @torch.inference_mode()
    def observe(self,row,*,protection=False):
        if self.terminal:return dict(self.terminal)
        t=int(row['step'])
        if self.last is not None and t!=self.last+1:raise ValueError('broken 200 Hz clock')
        if protection:return self.finish(t,'GUARD')
        if self.policy.start is not None and t-self.policy.start>=self.policy.r['budget_steps']:
            return self.finish(t,'BUDGET')
        if str(row['phase'])!='ADVANCE' or not bool(row['valid']):raise ValueError('invalid 200 Hz sample')
        p=np.asarray(row['own_pose'],dtype=float)
        xyz=np.asarray(row['fk'],dtype=float)@p[:3,:3].T+p[:3,3]
        if xyz.shape!=(2,3) or not np.isfinite(xyz).all():raise ValueError('invalid hand estimate')
        self.last=t
        self.tips.append(xyz)
        raw=self.encoder.observe(row)
        if raw is None:return None
        x=np.asarray(raw,dtype=np.float32).copy()
        x[[[148,151,154],[158,161,164]]]=(xyz-self.tips[0])/.020
        d=projection(self.point,self.normal,xyz)
        score,self.state=self.net.step(torch.from_numpy(x).reshape(1,1,241),self.state)
        s=float(score['p_trav'][0,0])
        f=self.policy.tick(t,s,x,d,self.normal)
        tick=dict(score=s,depth_mm=d.tolist(),input_step=t,authority=False)
        if f:
            tick.update(self._finish(f))
            self.terminal=tick
        return dict(tick)

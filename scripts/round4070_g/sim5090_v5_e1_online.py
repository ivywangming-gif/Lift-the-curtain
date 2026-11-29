"""Frozen E1 on current/past native proprioception; no direct RESP->PASS."""
from collections import deque
import numpy as np
from run_sim5090_v1 import ROOT,read,sha
from if_else_baseline import Reference,load_thresholds,feature_indices,_single_features,classify
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
from collision_clearance import _rotations


class FrozenE1Online:
    def __init__(self):
        old=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'
        frozen=read(old/'e1_adapter_diagnostic01.json')
        for run,digest in frozen['reference_hashes'].items():
            if sha(old/'g1'/run/'synchronized_bilateral_diagnostic.npz')!=digest:raise ValueError('E1 reference changed')
        self.refs={s:Reference(s,tuple(frozen['reference_hashes']),v['progress_m'],np.array(v['effort_mean']),v['tracking_rms']) for s,v in frozen['references'].items()}
        self.thresholds=load_thresholds(ROOT/'configs/proprioceptive_thresholds.json')
        self.rows=deque(maxlen=401);self.initial=None;self.rotation=None;self.events=[]

    def observe(self,t,q,q_cmd,effort,hands,velocity,root):
        if self.initial is None:
            self.initial=np.array(hands,copy=True);self.rotation=_rotations(np.asarray(root)[None,3:],1e-4)[0][0]
        columns=[q,q_cmd,effort];names=[]
        for prefix in ('q','q_cmd','effort'):names.extend(prefix+'/'+n for n in OFFICIAL_POLICY_JOINT_ORDER)
        for side,index in (('left',0),('right',1)):
            dx=((hands[index]-self.initial[index])@self.rotation)[0]
            vx=(velocity[index]@self.rotation)[0];columns.extend(([dx],[vx]))
            names.extend((side+'_hand_delta_initial_b/x',side+'_hand_velocity_initial_b/x'))
        self.rows.append((float(t),np.concatenate(columns)))
        while self.rows and t-self.rows[0][0]>2.+1e-9:self.rows.popleft()
        if round(t/.005)%20:return None
        if len(self.rows)<2:return None
        times=np.array([r[0] for r in self.rows]);x=np.stack([r[1] for r in self.rows]);indices=feature_indices(names)
        result={}
        for side in ('left','right'):
            features=_single_features(x,times,side,indices,self.thresholds,self.refs[side])
            result[side]=dict(rule=classify(features,self.thresholds),features=features)
        return result


def select_candidate(votes,attempted=()):
    rank={'RESPONSIVE':2,'UNCERTAIN':1,'BLOCKED':0}
    candidates=[s for s in ('right','left') if s not in attempted]
    return max(candidates,key=lambda s:rank.get(votes.get(s,{}).get('rule'),1)) if candidates else None

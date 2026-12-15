"""EA-V3 shadow observer. No end marker, label, family, truth or actuation."""
import json, hashlib, math
from pathlib import Path
from collections import deque
import numpy as np

BASE=Path(__file__).resolve().parent

class Gate:
    def __init__(self,names,rule):
        self.r=dict(rule)
        self.idx=[names.index(s+'/'+k+'/x') for k in ('delta','reference_progress','velocity') for s in ('left','right')]
        self.idx += [names.index('body/projected_gravity_'+a) for a in 'xy']
        self.idx += [names.index('v5_phase/ADVANCE'),names.index('observation/valid')]
        self.hist=deque(maxlen=5)
        self.scores=deque(maxlen=20)
        self.speed=None
        self.count=0
        self.last=self.commit=self.opportunity=None

    def tick(self,step,score,x):
        if self.last is not None and step!=self.last+10: raise ValueError('20Hz clock gap')
        if not math.isfinite(score) or not 0<=score<=1:raise ValueError('invalid score')
        if x.shape!=(241,) or not np.isfinite(x).all():raise ValueError('bad observation')
        l,h,a,b,u,v,g,j,adv,ok=map(float,x[self.idx])
        if ok!=1 or adv!=1:raise ValueError('expected valid ADVANCE')
        self.last=step
        self.count+=1
        r=self.r
        qualified=(min(l,h,a,b)>=r['travel_m'] and min(l/a,h/b)>=.70 and math.hypot(g,j)<.12)
        self.hist.append((l,h,qualified,score))
        self.scores.append(score)
        dv=(self.speed or 0)-(u+v)*.5
        self.speed=(u+v)*.5
        early=self.hist[0]
        ready=(len(self.hist)==5 and all(z[2] for z in self.hist)
               and min(l-early[0],h-early[1])>=r['follow_m'])
        if ready and self.opportunity is None:self.opportunity=step
        if self.commit or self.count<21:return self.commit
        prior=self.hist[-4][3]
        low=score<r['block_below']
        drop=prior>r['prior_above'] and prior-score>r['drop_above']
        if r['support']=='motion':
            low=low and (min(u,v)<.03 or score<.01)
        release=ready and min(z[3] for z in self.hist)>r['pass_above']
        if r['support']=='innovation':
            # Twenty-sample vote, positive follow-through and a contemporaneous veto.
            low=low and dv>=r['mean_decel_mps']
            release=(ready and not drop and min(z[3] for z in self.hist)>.15
                     and sum(s>r['pass_above'] for s in self.scores)>10)
        if low:why='LOW'
        elif release:why='FOLLOW'
        elif drop:why='DROP'
        else:return None
        self.commit=dict(step=step,frame=self.count,decision='PASSABLE' if why=='FOLLOW' else 'BLOCKED',
                         reason=why,score_P=score)
        return self.commit

class Observer:
    """Fresh instance per probe. Feed the same ordered raw 241-vector as the V1 scorer."""
    def __init__(self,package=BASE/'evidence'):
        import torch,sys
        sys.path.insert(0,str(BASE/'source'))
        from sim5090_expa_v2_models import CoreV4Memory
        root=Path(package)
        d=json.loads((root/'observer.json').read_bytes())
        path=root/d['checkpoint']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=d['sha256']:raise ValueError('checkpoint mismatch')
        cp=torch.load(path,map_location='cpu',weights_only=True)
        self.names=cp['feature_names']
        assert len(self.names)==241 and cp.get('sample_dt',.05)==.05
        self.net=CoreV4Memory(self.names,cp['feature_groups'],cp['mean'],cp['std'],True,False,sample_dt=.05)
        self.net.load_state_dict(cp['model'],strict=True)
        self.net.eval()
        self.gate=Gate(self.names,d['rule'])
        self.state=None

    def tick(self,step,observation):
        import torch
        x=np.asarray(observation,dtype=np.float32)
        with torch.inference_mode():
            out,state=self.net.step(torch.from_numpy(x).reshape(1,1,241),self.state)
            p=float(out['p_trav'][0,0])
        commit=self.gate.tick(step,p,x)
        self.state=state
        return dict(score_P=p,opportunity=self.gate.opportunity,first=dict(commit) if commit else None,authority=False)

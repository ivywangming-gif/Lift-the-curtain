"""20 Hz binary first-commit policy. Inputs are raw legal features and legal plane estimates only."""
import math
import numpy as np
from collections import deque
from statistics import median

RULE=dict(version='R2M90_SEQUENCE_1',target_mm=90.,tolerance_mm=5.,budget_steps=1100,
    low=.15,absolute_pass=.95,prior=.97,drop=.08,logit_drop=1.5,
    previous_speed=.020,mean_loss=.005,hand_loss=.010,stall=.012,
    joint_delta=.10,pass_median=.60,pass_floor=.15,lookback=3,score_window=5)
ARMS=[40,41,44,45,*range(48,58)]
def logit(p):
    p=max(1e-6,min(1-1e-6,p))
    return math.log(p/(1-p))

class Binary:
    def __init__(self,rule=RULE,baseline=False):
        self.r=dict(rule);self.baseline=baseline
        self.start=self.last=self.first=self.prev=None
        self.hist=deque(maxlen=self.r['score_window'])
        self.recent_speed=deque(maxlen=self.r['lookback'])
        self.reached=self.support=self.signal=None
        self.diag={}

    def end(self,step,cause):
        if self.first is not None:return self.first
        if self.last is None or step<self.last or cause not in ('GUARD','BUDGET','TARGET','SAFE_END'):
            raise ValueError('not a valid exploration terminal')
        return self.commit(step,'BLOCKED',cause,False)

    def commit(self,t,label,cause,active):
        self.first=dict(step=int(t),label=label,reason=cause,active=active)
        return self.first

    def tick(self,t,s,x,depth,normal=(1.,0.,0.)):
        if self.first:return self.first
        if self.last is not None and t!=self.last+10:raise ValueError('clock gap')
        if not math.isfinite(s) or not 0<=s<=1 or x.shape!=(241,) or not np.isfinite(x).all() or x[-1]!=1 or x[234]!=1:
            raise ValueError('invalid sample')
        if depth is not None and (np.shape(depth)!=(2,) or not np.isfinite(depth).all()):raise ValueError('bad depths')
        if self.start is None:self.start=t
        r=self.r
        if t-self.start>=r['budget_steps']:return self.end(self.start+r['budget_steps'],'BUDGET')
        self.last=t
        v=x[[[148,151,154],[158,161,164]]]@normal
        q=x[ARMS]
        lag=list(self.hist)[-r['lookback']:]
        fall=max(map(logit,lag),default=logit(s))-logit(s)
        drop=len(lag)==r['lookback'] and lag[0]>r['prior'] and lag[0]-s>r['drop']
        self.hist.append(s)
        prev,old=(v,q) if self.prev is None else self.prev
        self.prev=(v,q)
        dv=prev-v
        jerk=float(abs(q-old).max())
        moving=prev.mean()>r['previous_speed']
        stall=bool(moving and min(v)<r['stall'])
        braking=bool(moving and (dv.mean()>=r['mean_loss'] or stall))
        impulse=bool(moving and dv.max()>=r['hand_loss'] and jerk>=r['joint_delta'])
        # No warm-up count. First valid response can use even one previous observation.
        if self.baseline:
            signal=s<r['low'] or drop
            block=braking and signal
            positive=s>r['absolute_pass']
        elif r['version']=='R2M90_SEQUENCE_1':
            signal=(fall>=r['logit_drop'] or drop)
            block=signal and (impulse or stall or (braking and jerk>=r['joint_delta']))
            positive=median(self.hist)>r['pass_median'] and s>r['pass_floor'] and not stall and not signal
        else:
            # A high initial logit can fall substantially on a normal load.
            # Require net deceleration and a low score, or near-arrest of one hand.
            fall_ok=fall>=r['logit_drop']
            low=fall_ok and s<r['low']
            soft=fall_ok and s<.5
            high=fall_ok and max(lag,default=0)>r['prior']
            signal=low or soft or high or drop
            block=moving and ((low and (dv.mean()>=r['mean_loss'] or
                                      (dv.max()>=r['hand_loss'] and max(v)<=.055)))
                         or (soft and dv.mean()>=.010)
                         or ((high or drop) and (stall or (min(v)<.030 and impulse))))
            if r['version']=='R2M90_SEQUENCE_3':
                # The high-score drop spans 150 ms. An arrested hand can already be
                # stationary one sample before the network completes the drop.
                block=block or (drop and min(v)<r['stall'] and
                               max(self.recent_speed,default=0)>r['previous_speed'])
            positive=median(self.hist)>r['pass_median'] and s>r['pass_floor'] and not stall and not block
        self.recent_speed.append(float(v.mean()))
        self.diag=dict(fall=float(fall),velocity_loss=float(dv.mean()),joint_delta=jerk,
            impulse=impulse,stall=stall,signal=bool(signal),positive=bool(positive))
        if signal and self.signal is None:self.signal=t
        if positive and self.support is None:self.support=t
        ready=depth is not None and min(depth)>=r['target_mm']-r['tolerance_mm']
        if ready and self.reached is None:self.reached=t
        if block:return self.commit(t,'BLOCKED','RESPONSE',True)
        if ready and positive:return self.commit(t,'PASSABLE','DEPTH_AND_SCORE',True)
        if depth is not None and min(depth)>=r['target_mm']:return self.end(t,'TARGET')
        return None

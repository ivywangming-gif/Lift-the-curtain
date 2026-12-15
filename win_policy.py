"""Independent experimental observer. No actuator, cutoff, physics or end-of-sequence input."""
from collections import deque
import math

class Candidate:
    def __init__(self,spec):
        self.spec=dict(spec)
        self.hz=spec['hz']
        self.stride=200//self.hz
        self.window=deque(maxlen=spec['lag_frames'])
        self.last=None
        self.commit=None
        self.count=self.high=self.evidence=self.low=0

    def tick(self,step,score):
        if self.commit:return self.commit
        if not math.isfinite(score) or not 0<=score<=1:raise ValueError('probability')
        if self.last is not None and step!=self.last+self.stride:raise ValueError('clock gap')
        self.last=step
        self.count+=1
        r=self.spec
        prior=self.window[0] if len(self.window)==self.window.maxlen else None
        self.window.append(score)
        active=self.count>=r['first_block_frame']
        self.high=self.high+1 if self.count>=r['first_pass_frame'] and score>r['pass_above'] else 0
        low=active and score<r['block_below']
        self.low=self.low+1 if low else 0
        fall=active and prior is not None and prior>r['prior_above'] and prior-score>r['drop_above']
        self.evidence=self.evidence+1 if low or fall else 0
        mode=r['mode']
        if mode=='combined':
            low=low and (score<r['strong_below'] or self.low>=r['support'])
            fall=fall and score<r['fall_cap']
        if mode=='persistent':
            low=self.evidence>=r['support']
            fall=False
        if low:decision,reason='BLOCKED','LOW_OR_PERSISTENT'
        elif self.high>=r['consecutive_pass_frames']:decision,reason='PASSABLE','HIGH'
        elif fall and mode!='absolute':decision,reason='BLOCKED','DROP'
        else:return None
        self.commit=dict(step=step,decision=decision,frame=self.count,score_P=score,reason=reason)
        return self.commit

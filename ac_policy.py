"""No disk, scores for H/G, scene fields, controller deadlines, or privileged sensors."""
import math
from collections import deque
import numpy as np
from mm_policy import logit,Binary

ARM=np.array([[11,15,19,21,23,25,27],[12,16,20,22,24,26,28]])
V=[[148,151,154],[158,161,164]]
P='PASSABLE';B='BLOCKED'

class Response:
    """One instance per episode. u measures movement of the executed arm reference in mm/s."""
    def __init__(self,method,config):
        if method not in ('G','C','H','D1','D2'):raise ValueError('unsupported method')
        self.method=method
        self.rule=config
        self.hist=deque(maxlen=3);self.diag={}
        self.frozen=Binary(config['C']) if method=='C' else None
    def tick(self,t,x,d,n,u,score=None):
        if self.method=='C':
            if self.frozen.first:return None
            f=self.frozen.tick(t,score,x,d,n)
            return f['label'] if f and f['active'] else None
        if self.method=='G':return P if min(d)>=85 else None
        x=np.asarray(x);v=x[V]@n*1000
        q=x[29+ARM];e=x[87+ARM];track=x[116+ARM]
        pos=x[[[147,150,153],[157,160,163]]]@n*1000
        old=self.hist[-1] if self.hist else (u,v,q,e,track,score,np.zeros(2),pos)
        v50=(pos-old[7])*20
        avg=(old[0]+u)/2
        residual=avg-v
        acceleration=np.max(abs(q-old[2]),1)
        load=np.max(abs(e-old[3]),1)
        drift=np.linalg.norm(track,axis=1)-np.linalg.norm(old[4],axis=1)
        fall=0.
        if self.method.startswith('D'):
            fall=max((logit(h[5]) for h in self.hist),default=logit(score))-logit(score)
        demand=(avg>=30)&(u>=20)&(old[0]>=20)
        impulse=(acceleration>=.08)|(load>=.20)|(drift>=.002)
        sustained=(old[6]>=10)
        k=self.rule['residual']
        # Both the recent demand and the latest executed reference must disagree
        # with the response. Do not pair one hand's slowdown with the other's drive.
        limited=demand&(u-v>=10)&(avg-v50>=10)&(np.asarray(d)>=-15)
        strong=limited&(residual>=k)&(impulse|sustained|(residual>=25))
        weak=limited&(residual>=.5*k)&(old[1]-v>=6)&impulse
        signal=strong if self.method=='H' else ((strong|weak) & (fall>=2.))
        self.hist.append((u,v,q,e,track,score,residual,pos))
        self.diag=dict(fall=fall,asymmetry=float(abs(v[0]-v[1])),ready=min(d)>=85,
                       slowing=bool((((old[0]-u)>=10)&(old[0]>=20) | ((d>=85)&(u<20))).any()))
        for name,vals in dict(u=u,filtered=avg,v=v,v50=v50,residual=residual,effort=np.linalg.norm(e,axis=1),
                              effort_change=load,tracking=np.linalg.norm(track,axis=1),tracking_change=drift,
                              joint_change=acceleration,driven=demand,strong=strong,weak=weak).items():
            for j,hand in enumerate('LR'):self.diag[name+hand]=float(vals[j])
        if signal.any() and len(self.hist)>1:return B
        if min(d)>=85:return P
        return None

class Lifecycle:
    """07-style RETRACT_ONLY adapter. Acceptance is provisional until confirmed write."""
    def __init__(self,method):
        self.method=method
        self.pending=self.final=self.last_input=self.start=None
        self.events=[];self.clock=-1;self.serial=0
    def _check(self,t):
        if t<self.clock:raise ValueError('non-monotone event')
        self.clock=t
    def _cancel(self,t,status):
        if self.pending:
            self.pending['resolution']=dict(status=status,step=t,delay_steps=t-self.pending['request']['step'])
            self.pending=None
    def boundary(self,t,guard=False,terminal=None,qualified=False):
        self._check(t)
        if self.final:return self.final
        if self.pending and t>self.pending['expires']:self._cancel(t,'EXPIRED_OR_OFF_CLOCK')
        if self.start is not None and t>=self.start+1100:terminal='BUDGET'
        if guard or terminal:
            cause='GUARD' if guard else terminal
            self._cancel(t,cause)
            self.final=dict(label=B if guard or not qualified else P,step=t,cause=cause,applied=False)
        return self.final
    def propose(self,t,label,qualified,request_ns=None):
        if self.boundary(t) or t==self.last_input:return None
        if self.start is None:self.start=t
        if self.last_input is not None and t-self.last_input!=10:raise ValueError('new inference tick required')
        self.last_input=t
        if label is None:return None
        if label not in (P,B) or (label==P and not qualified):raise ValueError('invalid request')
        if self.pending:return None
        self.serial+=1
        req=dict(method=self.method,label=label,step=t,request_ns=request_ns,qualified=bool(qualified))
        self.pending=dict(id=self.serial,permission='RETRACT_ONLY',passage=False,request=req,expires=4*(t//4+1),accepted=None,resolution=None,applied=None)
        self.events.append(self.pending)
        return self.serial
    def accept(self,t,token,guard=False):
        if self.boundary(t,guard) or not self.pending or token!=self.pending['id'] or t!=self.pending['expires']:return False
        if self.pending['accepted'] is not None:return False
        self.pending['accepted']=t
        return True
    def consume(self,step,*,protected,terminal,qualified=False,delay_steps=0):
        """Call on 50 Hz boundaries, before target generation. Nothing is written here."""
        if not 0<=delay_steps<=3:raise ValueError('delay')
        if self.boundary(step,protected,'TERMINAL' if terminal else None,qualified):return None
        p=self.pending
        if not p or p['accepted'] is not None or step==p['request']['step']:return None
        available=p['request']['step']+delay_steps
        if step!=p['expires'] or step<available:
            self._cancel(step,'EXPIRED_OR_OFF_CLOCK')
            p['resolution']['available_step']=available
            return None
        if self.accept(step,p['id']):
            p['available_step']=available
            return self.method+'_'+p['request']['label']
    def acknowledge(self,event,token,guard=False):
        p=self.pending
        if not p or token!=p['id']:return False
        r=p['request'];t=event['write_step']
        if not (event['cause']==self.method+'_'+r['label'] and t==event['dispatch_step']==event['target_set_step']
                and r['request_ns']<=event['dispatch_ns']<=event['target_set_ns']<=event['write_ns']):
            raise ValueError('invalid write evidence')
        return self.written(t,token,guard,event['dispatch_ns'],event['target_set_ns'],event['write_ns'])
    def written(self,t,token,guard=False,dispatch_ns=None,target_set_ns=None,write_ns=None):
        if self.boundary(t,guard) or not self.pending or token!=self.pending['id']:return False
        p=self.pending
        if p['accepted']!=t:return False
        r=p['request'];cause=r['method']+'_'+r['label']
        p['applied']=dict(cause=cause,dispatch_step=p['accepted'],dispatch_ns=dispatch_ns,target_set_step=t,
                          target_set_ns=target_set_ns,write_step=t,write_ns=write_ns)
        p['resolution']=dict(status='SELECTED',step=t,delay_steps=t-r['step'],available_step=p.get('available_step',r['step']))
        self.final=dict(label=r['label'],step=t,cause=cause,applied=True)
        self.pending=None
        return True

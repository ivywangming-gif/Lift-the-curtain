"""Linux navigation adapter. G owns motion. All D1 requests are telemetry, never commands."""
from time import perf_counter_ns
from numbers import Integral
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from ac_native import Observer, projection
from ac_policy import B, P

SHAPES = dict(q=(29,), qdot=(29,), q_cmd=(29,), effort=(29,), upper_ref=(14,),
              planned_upper=(3,14), base_command=(3,), own_velocity=(2,), own_height=(),
              imu_ang_vel=(3,), gravity=(3,), own_pose=(4,4), fk=(2,3))
FIELDS = set(SHAPES) | {'step','phase','candidate','valid'}
ENDS = {'MM90_TARGET','ADVANCE_BUDGET','DEPTH_LIMIT','BIMANUAL_UNLOAD'}
RECOVERY = ('STOP_ADVANCE','RETRACT_STARTED','RETRACTED','STABLE')

def corroboration(request,diag):
    """One bounded comparison. No episode, geometry or truth fields."""
    if request != B:
        return []
    return [h for h in 'LR' if diag['strong'+h] and diag['v'+h] <= 12.
            and (diag['effort_change'+h] >= .20 or diag['tracking_change'+h] >= .002)]

def integer(t):
    return isinstance(t,Integral) and not isinstance(t,(bool,np.bool_)) and t>=0

class Probe:
    """One serial caller. All timestamps are monotonic ns in the same clock domain."""
    def __init__(self):
        self.state='IDLE'
        self.log=[]
        self.episode=None

    def reset(self,episode,*,point,normal,error_bound_mm,exposure_step,exposure_ns,phase=0,
              max_age_ns,recovery_timeout_ns):
        if self.state in ('ADVANCE','RECOVERING'):
            raise RuntimeError('finish or abort the current episode first')
        if not episode or not all(integer(v) for v in (exposure_step,exposure_ns,phase,max_age_ns,recovery_timeout_ns)):
            raise ValueError('invalid episode or timing')
        if not max_age_ns or not recovery_timeout_ns or phase>=10 or exposure_step%4:
            raise ValueError('invalid deadline or phase')
        self._model=Observer(point,normal,error_bound_mm,phase=phase,method='D1')
        self.episode=episode
        self.state='ADVANCE'
        self.start=self.next_step=exposure_step+1
        self.last_sample=self.last_event=exposure_ns
        self.max_age=max_age_ns
        self.recovery_timeout=recovery_timeout_ns
        self.protected=self.written=False
        self.decision=self.error=self.latest=self.deadline=None
        self.reached=np.zeros(2,bool)
        self.target=self.limit=False
        self.recovery=set()
        self.log=[dict(kind='PLANE',step=exposure_step,ns=exposure_ns,phase=phase)]
        return self.status()

    def status(self):
        return dict(episode=self.episode,state=self.state,decision=None if self.state=='FAULT' else deepcopy(getattr(self,'decision',None)),
                    protected=getattr(self,'protected',False),fault=getattr(self,'error',None),
                    stale_decision=self.state=='FAULT' and self.decision is not None,
                    complete=self.state=='COMPLETE',model_authority=False,stop_request=None,passage_authority=False)

    def abort(self,reason):
        self.state='FAULT'
        self.error=str(reason)
        self.log.append(dict(kind='FAULT',reason=self.error,ns=perf_counter_ns()))
        return self.status()

    def watchdog(self,now_ns):
        if self.state not in ('ADVANCE','RECOVERING'):
            return self.status()
        if not integer(now_ns) or now_ns<self.last_event:
            return self.abort('CLOCK')
        if self.state=='ADVANCE' and now_ns-self.last_sample>self.max_age:
            return self.abort('SENSOR_TIMEOUT')
        if self.state=='RECOVERING' and now_ns>self.deadline:
            return self.abort('RECOVERY_TIMEOUT')
        self.last_event=now_ns
        return self.status()

    def _end(self,step,cause,ns):
        self.protected=cause=='BIMANUAL_UNLOAD'
        label=B if self.protected or min(self.latest)<85 else P
        self.decision=dict(label=label,source='PROTECTION' if self.protected else 'G_TERMINAL',
                           cause=cause,step=int(step),ns=int(ns),depth_mm=self.latest)
        self.log.append(dict(kind='DECISION',**self.decision))
        self.state='RECOVERING'
        self.deadline=ns+self.recovery_timeout
        self.last_event=ns
        return self.status()

    def guard(self,step,ns):
        """Immediate independent protection callback, even on missing sensor data."""
        self.protected=True
        if self.state=='RECOVERING':
            self.log.append(dict(kind='GUARD_DURING_RECOVERY',step=step,ns=ns))
            return self.abort('PROTECTION_DURING_RECOVERY')
        if self.state!='ADVANCE':
            return self.status()
        if not integer(step) or not integer(ns) or ns<self.last_event or step!=self.next_step or ns-self.last_sample>self.max_age:
            return self.abort('GUARD_WITH_INVALID_CLOCK')
        return self._end(step,'BIMANUAL_UNLOAD',ns)

    def observe(self,row,*,sample_ns,now_ns,terminal=None,protected=False):
        if self.state!='ADVANCE':
            if protected and self.state=='RECOVERING':
                return self.guard(self.next_step,now_ns)
            return self.status()
        if protected or terminal=='BIMANUAL_UNLOAD':
            return self.guard(self.next_step,now_ns)
        try:
            return self._observe(row,sample_ns,now_ns,terminal)
        except (TypeError,KeyError,ValueError,IndexError,RuntimeError,FloatingPointError) as exc:
            return self.abort(str(exc))

    def _observe(self,row,sample,now,end):
        if set(row)!=FIELDS or not integer(row['step']) or row['step']!=self.next_step:
            raise ValueError('non-contract fields or broken 200 Hz clock')
        t=int(row['step'])
        if (not integer(sample) or not integer(now) or not self.last_sample<sample<=now
            or now<self.last_event or now-sample>self.max_age or sample-self.last_sample>self.max_age):
            raise ValueError('missing, stale or out-of-order timestamp')
        if str(row['phase'])!='ADVANCE' or not isinstance(row['valid'],(bool,np.bool_)) or not row['valid'] or row['candidate']!=0:
            raise ValueError('invalid exploration sample')
        for key,shape in SHAPES.items():
            if np.shape(row[key])!=shape or not np.isfinite(row[key]).all():
                raise ValueError('invalid '+key)
        pose=row['own_pose']; R=pose[:3,:3]; g=row['gravity']
        if (not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0 or
            not np.allclose(pose[3],[0,0,0,1]) or not np.isclose(np.linalg.norm(g),1.,atol=.01)):
            raise ValueError('invalid odometry or gravity')
        obs=self._model
        if t==self.start and (obs.n@R[:,0]<.8 or obs.n@(obs.point-pose[:3,3])<=0):
            raise ValueError('plane facing away')
        tilt=Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0]).as_matrix()
        d=projection(obs.point,obs.n,row['fk']@(R@tilt).T+pose[:3,3])
        self.latest=d.tolist()
        self.reached|=d>=90
        self.target|=bool(self.reached.all() and min(d)>=85)
        self.limit|=bool(max(d)>=94)
        self.last_sample=sample
        self.last_event=now
        self.next_step+=1
        if end is not None and (end not in ENDS or t%4 or
                (end=='MM90_TARGET' and not self.target) or (end=='DEPTH_LIMIT' and not self.limit)):
            raise ValueError('invalid G boundary')
        if end:
            return self._end(t,end,now)
        if t-self.start+1>=1100:
            return self.abort('MISSING_G_BUDGET_EVENT')
        if t%4==0 and (self.target or self.limit):
            return self.abort('MISSING_G_SPATIAL_EVENT')
        begin=perf_counter_ns()
        out=obs.observe(row)
        done=perf_counter_ns()
        result=self.status()
        if out:
            hands=corroboration(out['request'],obs.rule.diag)
            tick=dict(kind='SHADOW',step=t,sample_ns=sample,received_ns=now,begin_ns=begin,
                      done_ns=done,score=out['score'],depth_mm=self.latest,d1=out['request'],
                      advisory=B if hands else None,hands=hands,expires_step=4*(t//4+1),
                      model_applied=False)
            self.log.append(tick)
            result['shadow']=deepcopy(tick)
        return result

    def record_write(self,event):
        """Supply the real G event only. Decision and actuator acknowledgement are distinct."""
        if self.state!='RECOVERING' or self.written:
            return self.abort('UNEXPECTED_WRITE')
        try:
            steps=[event[k+'_step'] for k in ('dispatch','target_set','write')]
            times=[event[k+'_ns'] for k in ('dispatch','target_set','write')]
            if (not all(integer(t) for t in steps+times) or steps!=[self.decision['step']]*3
                or event['cause']!=self.decision['cause'] or
                not self.last_event<=times[0]<=times[1]<=times[2]<=self.deadline):
                return self.abort('WRITE_MISMATCH')
        except (KeyError,TypeError):
            return self.abort('INVALID_WRITE')
        self.last_event=times[2]
        self.written=True
        self.log.append(dict(kind='G_WRITE',event={k:event[k] for k in
            ('cause','dispatch_step','target_set_step','write_step','dispatch_ns','target_set_ns','write_ns')}))
        return self.status()

    def motion(self,event,step,ns):
        if (self.state!='RECOVERING' or not self.written or event not in RECOVERY or event in self.recovery
            or not integer(step) or not integer(ns) or not self.last_event<=ns<=self.deadline
            or step<self.next_step or (event=='RETRACTED' and not {'STOP_ADVANCE','RETRACT_STARTED'}<=self.recovery)
            or (event=='STABLE' and 'RETRACTED' not in self.recovery)):
            return self.abort('INVALID_RECOVERY_EVENT')
        self.last_event=ns
        self.next_step=step
        self.recovery.add(event)
        self.log.append(dict(kind=event,step=step,ns=ns))
        if event=='STABLE':
            self.state='COMPLETE'
        return self.status()

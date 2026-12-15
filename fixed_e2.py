# Verbatim E2 from source/sim5090_core_rules.py, without Native imports.
import numpy as np
DEFAULT=dict(version='CORE_RULES_V1_UNCALIBRATED',instant_tracking_increase_rad=.045,
    load_increase_nm=4.,minimum_progress_m=.15,minimum_progress_ratio=.7,
    body_tilt_max=.12,windows_s=[.1,.3,.5],selection='Engineering initialization; NOT selected on Test; replace only using Train/Validation')

class CoreRules:
    def __init__(self,names,kind='E1',window=.3,thresholds=None):
        self.names=names;self.kind=kind;self.window=window;self.p=thresholds or DEFAULT;self.rows=[];self.times=[];self.last=[]
        self.i={n:i for i,n in enumerate(names)};self.baseline=None
    def observe(self,t,x,phase):
        x=np.asarray(x);self.rows.append(x);self.times.append(float(t));a=np.asarray(self.rows);tt=np.asarray(self.times)
        # Baseline is the first actual current sample, never a class-specific control.
        if self.baseline is None:self.baseline=x.copy()
        window=a[tt>=t-self.window]if self.kind=='E2'else a[-1:]
        votes={};score=[]
        for side in ('left','right'):
            arm=[i for i,n in enumerate(self.names)if n.startswith('tracking_error/'+side+'_')and any(k in n for k in ('shoulder','elbow','wrist'))]
            effort=[i for i,n in enumerate(self.names)if n.startswith('effort/'+side+'_')and any(k in n for k in ('shoulder','elbow','wrist'))]
            tracking=float(np.sqrt((window[:,arm]**2).mean()))
            baseline_tracking=float(np.sqrt((self.baseline[arm]**2).mean()))
            load=float(np.mean(np.linalg.norm(window[:,effort]-self.baseline[effort],axis=1)))
            progress=float(x[self.i[side+'/delta/x']]);vx=float(np.mean(window[:,self.i[side+'/velocity/x']]))
            # Reference progress is independently recorded FK target from the known reference.
            # Do not divide in HOLD or when no positive reference increment exists.
            refidx=self.i.get(side+'/reference_progress/x');ref=float(x[refidx])if refidx is not None else None
            ratio=None if phase!='ADVANCE'or ref is None or ref<=.005 else progress/ref
            resist=(tracking-baseline_tracking>self.p['instant_tracking_increase_rad']and load>self.p['load_increase_nm'])
            # Zero HOLD velocity by itself is deliberately not evidence of obstruction.
            blocked=phase=='ADVANCE'and resist and vx<.012 and ratio is not None and ratio<.5
            body=[self.i['body/projected_gravity_'+s]for s in ('x','y')]
            stable=float(np.linalg.norm(x[body]))<self.p['body_tilt_max']
            admissible=stable and not resist and progress>=self.p['minimum_progress_m']and(ref is not None and ref>.005 and progress/ref>=self.p['minimum_progress_ratio'])
            state='BLOCKED_EVIDENCE'if blocked else'RESPONSIVE_CONTINUE'if not resist else'HOLD_AND_REASSESS'
            votes[side]=dict(state=state,progress_m=progress,reference_progress_m=ref,progress_ratio=ratio,tracking_rms_rad=tracking,load_change_nm=load,velocity_mps=vx,admissible_at_full_budget=bool(admissible))
            score.append(progress-tracking)
        # Online output before completed bounded history is CONTINUE/HOLD, not a reference label.
        action='HOLD'if all(v['state']=='BLOCKED_EVIDENCE'for v in votes.values())else'CONTINUE'
        result=dict(time_s=float(t),phase=phase,action=action,votes=votes,candidate=('left','right')[int(np.argmax(score))])
        self.last=result;return result
    def finalize(self):
        r=dict(self.last);eligible=[s for s,v in r['votes'].items()if v['admissible_at_full_budget']]
        r['decision']='PASSABLE'if eligible else'BLOCKED';r['candidate']=max(eligible,key=lambda s:r['votes'][s]['progress_m'])if eligible else None
        r['binary_budget_mapping']='Lack of sufficient PASS evidence at budget -> BLOCKED; positive truth then counts FN'
        return r

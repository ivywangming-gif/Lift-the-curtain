"""Bounded reference exploration, separate from learned navigation decisions.

Only proprioception, executed actions and visible obstacle geometry enter this
controller. Native collision checks stay outside as an independent supervisor.
Each reference side starts from initial conditions: no USD-state restoration.
"""
import numpy as np

PHASES = ('APPROACH','STABILIZE','ARMS_EXTENDED','CENTRAL_PROBE','UNLOAD',
          'REPOSITION','SIDE_EXTEND','SIDE_PROBE','PASSAGE','REFERENCE_SETTLE','POINTGOAL',
          'RETREAT','DETOUR_LATERAL','DETOUR_FORWARD','DETOUR_RETURN','GOAL_REACHED')
EXPLORATION_PHASES = ('ARMS_EXTENDED','CENTRAL_PROBE','UNLOAD','REPOSITION','SIDE_EXTEND','SIDE_PROBE')
PROTOCOL = dict(id='SIM5090_NATURAL_V5_REFERENCE_V3',dt_s=.005,arm_speed_rps=.15,
    central_s=12.,side_s=12.,extension_s=8.,unload_max_s=18.,reposition_max_s=18.,
    passage_max_s=35.,settle_s=2.,maximum_exploration_s=90.,maximum_candidate_confirmations=1,
    obstacle_halfwidth_margin_m=.05,body_swept_halfwidth_m=.23,
    candidate_offset_max_m=.25,nearfield_m=.10,body_speed_mps=.06,
    label_scope='Registered reference action capability, not universal impossibility.',
    model_control=False,maximum_formal_attempts_per_side=1,
    causal_hand_speed_slowdown_mps=.10,nearfield_pause_s=.5,recovery_revision=1)


def final_navigation_decision(p_now, certified, remaining, q_continue=None,
                              false_pass_cost=20.,false_reject_cost=1.,p_any_ref=None):
    """No third final class. Missing reference truth remains missing elsewhere."""
    p=np.asarray(p_now,dtype=float);cert=np.asarray(certified,dtype=bool)
    if p.shape!=(2,) or cert.shape!=(2,) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid side probabilities/certification')
    any_p=float(max(p) if p_any_ref is None else p_any_ref)
    costs=np.r_[false_pass_cost*(1-p),false_reject_cost*any_p]
    costs[:2][~cert]=np.inf
    best=int(np.argmin(costs))
    if remaining and (q_continue is None or float(q_continue)<costs[best]):
        return dict(action='CONTINUE',final=False,side=None)
    if best<2:
        return dict(action='PASSABLE',final=True,side=('left','right')[best])
    return dict(action='BLOCKED',final=True,side=None,
        reason='BUDGET_OR_OPPORTUNITIES_EXHAUSTED' if not remaining else 'EXPECTED_REJECTION_COST')


def candidate_offset(width):
    available=width/2-PROTOCOL['body_swept_halfwidth_m']-PROTOCOL['obstacle_halfwidth_margin_m']
    return None if available<=0 else min(PROTOCOL['candidate_offset_max_m'],available)


class ReferencePolicy:
    def __init__(self,plane,width,side='right',center_y=0.,central_s=12.):
        self.plane=float(plane);self.width=float(width);self.side=side;self.center_y=float(center_y)
        self.offset=candidate_offset(width);self.y=center_y+(1 if side=='left' else -1)*(self.offset or 0.)
        self.phase='APPROACH';self.started=0.;self.events=[];self.episode_started=None
        self.arm_entry=None;self.root_entry=None;self.decision=None;self.reference_success=None
        self.reference_reason=None;self.reference_settled=False;self.done=False
        self.central_s=central_s;self.rigid_stop=False;self.central_rigid=False
        self.side_confirmed=False;self.passage_started=None;self.motion=[];self.progress=[]
        self.legal_cutoff_step=None;self.geometry_invalid=self.offset is None
        self.previous_hand_sample=None;self.nearfield_pause_until=-1.

    def transition(self,phase,t,reason,step):
        self.phase=phase;self.started=t;self.arm_entry=None;self.root_entry=None
        self.events.append(dict(phase=phase,time_s=t,control_step=step,reason=reason))
        if phase=='SIDE_PROBE':self.side_confirmed=True
        if phase in ('PASSAGE','REFERENCE_SETTLE') and self.legal_cutoff_step is None:
            self.legal_cutoff_step=step
        if phase=='PASSAGE':self.passage_started=t

    def step(self,t,root,hands,palm_depth,q_upper,upper,walk,extend,ik,rigid_contact,
             tracking,base_speed,tilt,all_body_clear=False,step=0):
        root=np.asarray(root);hands=np.asarray(hands);old=self.phase
        vx=0.
        if self.previous_hand_sample is not None:
            previous_t,previous_hands=self.previous_hand_sample
            if t>previous_t:vx=float(np.max(np.abs((hands[:,0]-previous_hands[:,0])/(t-previous_t))))
        self.previous_hand_sample=(t,hands.copy())
        if self.arm_entry is None:self.arm_entry=upper.copy();self.root_entry=root.copy()
        command=None;desired=None;target=upper.copy();elapsed=t-self.started
        reference=extend.copy();phase=self.phase
        if self.episode_started is not None and phase in EXPLORATION_PHASES and t-self.episode_started>PROTOCOL['maximum_exploration_s']:
            self.reference_reason='EXPLORATION_PROTOCOL_INCOMPLETE';self.transition('RETREAT',t,self.reference_reason,step)
            phase=self.phase
        if phase=='APPROACH':
            command=walk((self.plane-.65,self.center_y),.12)
            target=np.zeros(14)
            if root[0]>=self.plane-.70:self.transition('STABILIZE',t,'VISIBLE_APPROACH_STANDOFF',step)
        elif phase=='STABILIZE':
            target=np.zeros(14)
            if elapsed>=1. and base_speed<.10:
                self.episode_started=t;self.transition('ARMS_EXTENDED',t,'BASE_STABLE',step)
        elif phase in ('ARMS_EXTENDED','SIDE_EXTEND'):
            a=np.clip(elapsed/8.,0,1);a=a*a*(3-2*a);target=self.arm_entry*(1-a)+reference*a
            if elapsed>=8.:
                if min(hands[:,2])<.9 or min(hands[:,0]-root[0])<.25:
                    self.reference_reason='HAND_POSE_TECHNICALLY_UNREACHED';self.transition('RETREAT',t,self.reference_reason,step)
                else:self.transition('CENTRAL_PROBE' if phase=='ARMS_EXTENDED' else 'SIDE_PROBE',t,'BENT_ELBOW_HANDS_IN_FRONT',step)
        elif phase in ('CENTRAL_PROBE','SIDE_PROBE'):
            yy=self.center_y if phase=='CENTRAL_PROBE' else self.y
            desired=hands.copy();desired[:,0]=np.minimum(hands[:,0]+.025,self.plane+.10-.13)
            desired[:,1]=yy+np.array([.13,-.13]);desired[:,2]=1.05
            target=ik(desired,upper)
            target=np.clip(target,reference-.20,reference+.20)
            command=walk((min(self.root_entry[0]+.30,self.plane-.25),yy),.06)
            # Respond BEFORE the independent 0.20 m/s protection. Measured FK
            # change is causal proprioception, not a raised safety threshold.
            if max(palm_depth)>=-.15 and vx>.10:self.nearfield_pause_until=t+.5
            if t<self.nearfield_pause_until:
                target=upper.copy();command=None
            if rigid_contact or max(palm_depth)>=.10 or elapsed>=(self.central_s if phase=='CENTRAL_PROBE' else 12.):
                if phase=='CENTRAL_PROBE':
                    self.central_rigid=bool(rigid_contact)
                    self.transition('UNLOAD',t,'CENTRAL_BUDGET_OR_PROTECTION; NOT_A_PASS_LABEL',step)
                elif rigid_contact:
                    self.rigid_stop=True;self.reference_success=False
                    self.reference_reason='ACTUAL_SIDE_PROBE_RIGID_PROTECTIVE_STOP'
                    self.transition('REFERENCE_SETTLE',t,self.reference_reason,step)
                else:self.transition('PASSAGE',t,'REGISTERED_REFERENCE_TRAVERSAL_ATTEMPT_NOT_MODEL_PASS',step)
        elif phase=='UNLOAD':
            target=np.zeros(14);command=walk((self.plane-.70,self.center_y),.06)
            if elapsed>=8. and max(palm_depth)<-.06 and tracking<.15 and root[0]<=self.plane-.64:
                if self.geometry_invalid:
                    self.reference_reason='NO_GEOMETRICALLY_LEGAL_CANDIDATE';self.transition('RETREAT',t,self.reference_reason,step)
                else:self.transition('REPOSITION',t,'ACTUAL_HAND_WITHDRAWAL_AND_TRACKING_RECOVERED',step)
            elif elapsed>=18.:
                self.reference_reason='UNLOAD_TECHNICALLY_UNREACHED';self.transition('RETREAT',t,self.reference_reason,step)
        elif phase=='REPOSITION':
            # Preserve the actually unloaded stand-off. FALCON's diagonal gait
            # at tiny forward commands can drift backwards while reaching Y.
            target=np.zeros(14);command=walk((self.root_entry[0],self.y),.12)
            if abs(root[1]-self.y)<.06 and abs(root[0]-self.root_entry[0])<.10 and elapsed>=1.:
                self.transition('SIDE_EXTEND',t,'LEGAL_INSIDE_WIDTH_CANDIDATE_REACHED',step)
            elif elapsed>=18.:
                self.reference_reason='REPOSITION_TECHNICALLY_UNREACHED';self.transition('RETREAT',t,self.reference_reason,step)
        elif phase=='PASSAGE':
            target=reference.copy();target[[1,8]]+=np.array([.10,-.10])
            command=walk((self.plane+.9,self.y),.06)
            self.progress.append((t,float(root[0])))
            if rigid_contact:
                self.rigid_stop=True;self.reference_success=False;self.reference_reason='ACTUAL_REFERENCE_RIGID_PROTECTIVE_STOP'
                self.transition('REFERENCE_SETTLE',t,self.reference_reason,step)
            elif all_body_clear:
                self.reference_success=True;self.reference_reason='NATIVE_ALL_BODY_CLEAR_INSIDE_ORIGINAL_WIDTH'
                self.transition('REFERENCE_SETTLE',t,self.reference_reason,step)
            elif elapsed>=35.:
                self.reference_success=False;self.reference_reason='COMPLETE_REGISTERED_BOUNDED_REFERENCE_NO_PASSAGE'
                self.transition('REFERENCE_SETTLE',t,self.reference_reason,step)
        elif phase=='REFERENCE_SETTLE':
            target=self.arm_entry.copy()
            if elapsed>=2. and base_speed<=.06 and tilt<=.12:
                self.reference_settled=True
                self.decision='PASSABLE' if self.reference_success else 'BLOCKED'
                self.transition('POINTGOAL' if self.reference_success else 'RETREAT',t,'STABLE_REFERENCE_END',step)
            elif elapsed>=8.:
                self.reference_success=None;self.reference_reason='REFERENCE_SETTLE_FAILED'
                self.transition('RETREAT',t,self.reference_reason,step)
        elif phase=='POINTGOAL':
            target=reference.copy();command=walk((self.plane+2.,self.y),.12)
            if root[0]>=self.plane+1.93:self.transition('GOAL_REACHED',t,'DIRECT_POINTGOAL',step)
        elif phase=='RETREAT':
            self.decision='BLOCKED';target=np.zeros(14)
            # Track the selected unloaded corridor, not the instantaneous Y
            # error. The latter removes all feedback against lateral drift.
            command=walk((self.plane-.75,self.y),.12) if root[0]>self.plane-.68 else None
            if elapsed>=8. and root[0]<=self.plane-.68:
                self.transition('DETOUR_LATERAL',t,'UNLOADED_BEFORE_BYPASS',step)
            elif elapsed>=25.:
                self.done=True
        elif phase=='DETOUR_LATERAL':
            target=np.zeros(14);command=walk((self.plane-.75,self.center_y+1.4),.12)
            if root[1]>=self.center_y+1.34:self.transition('DETOUR_FORWARD',t,'BYPASS_NOT_DIRECT_PASSAGE',step)
        elif phase=='DETOUR_FORWARD':
            target=np.zeros(14);command=walk((self.plane+2.,self.center_y+1.4),.12)
            if root[0]>=self.plane+1.93:self.transition('DETOUR_RETURN',t,'BEHIND_VISIBLE_OBSTACLE',step)
        elif phase=='DETOUR_RETURN':
            target=np.zeros(14);command=walk((self.plane+2.,self.center_y),.12)
            if abs(root[1]-self.center_y)<.06:self.transition('GOAL_REACHED',t,'DETOUR_POINTGOAL',step)
        elif phase=='GOAL_REACHED':
            target=np.zeros(14)
            if elapsed>=3.:self.done=True
        # Reference continuity and genuine actuator limits remain independent.
        upper=upper+np.clip(target-upper,-.15*.005,.15*.005)
        return upper,command,desired

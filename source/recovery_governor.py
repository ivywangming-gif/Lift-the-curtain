"""Model-free bimanual reference shaping. No environment or outcome arguments."""
from dataclasses import dataclass,field

import numpy as np

DT=.02
# Measured 50 Hz upper RMS tracking error rise over the initial quiet bias,
# both arms pooled, upper envelope by .05 progress bins (win4070/free).
# Digest of control_50hz.npz: d77abc686d43e05e20d84df27cb445ec7f5bc6a4931495f2f2d9ace6637e8e38.
# Constant continuation after .75: the empty R4 example ended near .77.
PROGRESS=np.arange(16)*.05
FREE=np.array([0,.00180,.00317,.00484,.00651,.00842,.01041,.01247,
               .01470,.01639,.01781,.01898,.01989,.02092,.02135,.02179])


def smooth(v):
    y=np.clip(v,0.,1.)
    return y*y*(3.-2.*y)


@dataclass
class CoupledGovernor:
    risk: np.ndarray=field(default_factory=lambda:np.zeros(2))
    persistence: np.ndarray=field(default_factory=lambda:np.zeros(2))
    ref_rate: np.ndarray=field(default_factory=lambda:np.zeros(2))
    release: bool=False
    scale: float=1.
    bilateral_confirmation: bool=False
    both_loaded: bool=False

    def update(self,progress,error_rise,load,requested_velocity,measured_velocity,tracking_gap=None):
        """All velocities are tip velocities projected on the same heading.

        Unconstrained requested velocity is used for the lag denominator, so
        a zero commanded increment cannot erase a previous load indication.
        """
        values=np.array([progress,error_rise,load,requested_velocity,measured_velocity],float)
        if values.shape!=(5,2) or not np.isfinite(values).all():
            raise ValueError('INVALID_PROPRIOCEPTION')
        excess=error_rise-np.interp(progress,PROGRESS,FREE)
        self.ref_rate=.5*(self.ref_rate+requested_velocity)
        moving=smooth((self.ref_rate-.006)/.014)
        lost=moving*smooth((.8-measured_velocity/np.maximum(.01,self.ref_rate))/.65)
        # Require corroboration of tracking error by lost progress. Neither
        # slow compliant motion alone nor routine wrist effort implies a wall.
        evidence=lost*smooth((excess-.001)/.007)
        strong=np.maximum(smooth((excess-.016)/.018),smooth((load-.45)/.25))
        # The first wall response can reduce wrist RMS. At this time the
        # previous residual already outran the real PD target. Unlike effort
        # alone, that mismatch plus stalled FK diagnoses a loaded reference.
        gap=np.zeros(2) if tracking_gap is None else np.asarray(tracking_gap)
        if gap.shape!=(2,) or not np.isfinite(gap).all():raise ValueError('INVALID_TARGET_GAP')
        coupled=lost*smooth((gap-.002)/.008)
        self.risk=np.maximum(np.maximum(evidence,strong),coupled)
        self.persistence=np.where(self.risk>=.40,self.persistence+DT,0.)
        self.scale=float(1.-.93*np.max(self.risk))
        # V3: simultaneous, independently corroborated losses on both arms
        # replace the second time sample for one arm. One-sided motion keeps
        # the V1/V2 logic. Restrict the exception to actual target lag.
        self.both_loaded=bool(self.bilateral_confirmation and np.min(coupled)>=.20)
        self.release=bool(self.release or self.both_loaded or np.max(coupled)>.72 or np.max(self.persistence)>=2*DT or
                          np.any(error_rise>.08) or np.any(load>.70))
        if self.release:self.scale=0.
        return self.scale,self.release


def path_step(path,progress,current,increment,rate):
    """Advance in path space only as far as the joint reference slew allows.

    The reference stays on the path even near knots. Never queue the
    unexecuted fraction, in either direction.
    """
    target=np.clip(progress+increment,0.,1.)
    def at(p):
        return np.concatenate([path(v)[7*h:7*h+7] for h,v in enumerate(p)])
    if np.max(abs(at(progress)-current))>2.e-5:
        raise ValueError('REFERENCE_NOT_ON_PATH')
    if np.max(abs(at(target)-current))>DT*rate:
        lo,hi=0.,1.
        for _ in range(18):
            mid=.5*(lo+hi)
            if np.max(abs(at(progress+mid*(target-progress))-current))<=DT*rate:lo=mid
            else:hi=mid
        target=progress+lo*(target-progress)
    return target,at(target)


def tip_pair(skill,upper):
    # Identical hand links and offsets to OrdinarySkills.record_physics_sample().
    joints=dict(zip(skill.official_joint_names[15:],upper))
    out=[]
    for h,name in enumerate(('left_rubber_hand','right_rubber_hand')):
        pose=skill.kinematics.pose(name,joints)
        out.append(pose[:3,3]+pose[:3,:3]@skill.tip_offsets[h].cpu().numpy())
    return np.asarray(out)


def reference(skill,err,load,t,dt_path):
    if not hasattr(skill,'recovery_ctrl'):
        skill.recovery_ctrl=CoupledGovernor(bilateral_confirmation=skill.protocol.get('recovery_governor')=='COUPLED_V3')
    ctrl=skill.recovery_ctrl
    advance=skill.phase=='extend'
    current=skill.upper[0].cpu().numpy().copy()
    progress=skill.core_progress.copy()
    old_rate=skill.args.upper_target_rate
    if advance:
        _,next_q=path_step(skill.path_reference,progress,current,dt_path,old_rate)
        requested=(tip_pair(skill,next_q)-tip_pair(skill,current))[:,0]/DT
        measured=skill.legal_tip_velocity@skill.odom.pose[:3,0]
        raw=.25*skill.previous_action[0,15:].cpu().numpy()
        residual=np.clip(raw,-skill.args.upper_residual_bound,skill.args.upper_residual_bound)
        gap=np.max(abs(current+residual-skill.target[0,15:].cpu().numpy()).reshape(2,7),axis=1)
        scale,release=ctrl.update(progress,err-skill.core_baseline,load,requested,measured,gap)
        skill.recovery_scale=scale
        skill.recovery_risk=ctrl.risk.copy()
        skill.core_stall=ctrl.persistence.copy()
        exhausted=t-skill.motion_origin>=skill.protocol['advance_budget_s'] or np.all(progress>=1-1.e-7)
        if release or exhausted:
            skill.core_cutoff_step=skill.elapsed
            if release:
                for h in np.flatnonzero((ctrl.persistence>=2*DT)|(ctrl.risk>.72)|ctrl.both_loaded|(load>.70)|(err-skill.core_baseline>.08)):
                    skill.core_block_events.append(dict(step=skill.elapsed,time_s=t,hand=int(h),
                        reason='BILATERAL_TARGET_LAG' if ctrl.both_loaded else 'COUPLED_REFERENCE_UNLOAD',risk=float(ctrl.risk[h]),
                        error_increase_rad=float(err[h]-skill.core_baseline[h]),load_ratio=float(load[h])))
                skill.core_frozen[:]=True
            skill.transition('retract','BIMANUAL_UNLOAD' if release else 'ADVANCE_BUDGET')
        elif getattr(skill,'pointgoal_policy',None) is not None and skill.pointgoal_policy.apply(skill.elapsed):
            # Safety and budget always win a tie. Use the same return path below.
            skill.core_cutoff_step=skill.elapsed
            skill.experiment_b.decision(skill)
            skill.transition('retract','R2M_'+skill.pointgoal_policy.applied['decision'])
        else:
            skill.core_phase='ADVANCE'
            skill.core_progress,desired=path_step(skill.path_reference,progress,current,
                dt_path*skill.governor_scale*scale,old_rate)
            skill.core_peak_progress=np.maximum(skill.core_peak_progress,skill.core_progress)
            return desired
    # Includes first release tick. Preserve the original path, slew and
    # learned action. Do not freeze the loaded reference or chase measured q.
    skill.core_phase='RETRACT'
    skill.recovery_scale=0.
    extra=err-skill.core_baseline-np.interp(progress,PROGRESS,FREE)
    rate=1.+float(np.max(smooth(extra/.016)))
    skill.core_retract_scale=rate
    skill.core_progress,desired=path_step(skill.path_reference,progress,current,-dt_path*rate,old_rate)
    # A pending residual can still increase the motor target after reference
    # reversal. Block only contrary joint increments on the first 80 ms.
    if ctrl.release and skill.elapsed-skill.core_cutoff_step<16:
        skill.recovery_reverse_delta=desired-current
    else:
        skill.recovery_reverse_delta=None
    if np.max(skill.core_progress)<=1.e-6:
        skill.transition('final_settle','CORE_REFERENCE_FULL_RETURN')
    elif t-skill.phase_entered>45:
        skill.abort('CORE_RETRACT_REFERENCE_TIMEOUT')
    return desired


def odometry_settled(samples,xy):
    """Require one complete second of low planar excursion at control rate.

    Only the legal encoder/IMU foot-odometry position is admitted. This
    supplements the original quiet gate, never the 12 s deadline.
    """
    xy=np.asarray(xy,dtype=float)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('INVALID_LEGAL_ODOMETRY')
    samples.append(xy.copy())
    del samples[:-51]
    return len(samples)==51 and np.ptp(samples,axis=0).max()<=.007

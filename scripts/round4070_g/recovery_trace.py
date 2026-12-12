"""Offline diagnostics. Targets at step k are applied for steps k+1 through k+4."""
import numpy as np


def capture_command(e, action, residual, target):
    if not hasattr(e,'recovery_rows'):
        e.recovery_rows=[]
    def arr(x):
        return x.detach().cpu().numpy().copy()
    d=e.robot.data
    q=d.joint_pos[0,e.to_official]
    dq=d.joint_vel[0,e.to_official]
    p=e.core_progress.copy()
    ref=arr(e.upper[0])
    planned=np.concatenate([e.path_reference(v)[7*h:7*h+7] for h,v in enumerate(p)])
    prev=e.target[0]
    e.recovery_rows.append(dict(step=e.elapsed,t=e.elapsed*e.dt,phase=e.phase,
        progress=p,planned=planned,ref=ref,frozen=e.core_frozen.copy(),stall=e.core_stall.copy(),
        q=arr(q),dq=arr(dq),cmd=arr(target[0]),previous_cmd=arr(prev),
        action=arr(action[0]),residual=arr(residual[0]),history=arr(e.history[0]),
        pd_prior=arr(e.kp*(prev-q)-e.kd*dq),applied_prior=arr(d.applied_torque[0,e.to_official]),
        legal_velocity=e.legal_tip_velocity.copy(),own_velocity=e.filtered_velocity.copy(),
        gyro=arr(d.root_ang_vel_b[0]),scale=e.governor_scale,walk=float(e.walk[0]),
        risk=np.asarray(getattr(e,'recovery_risk',np.zeros(2))).copy(),
        advance_scale=float(getattr(e,'recovery_scale',1.))))

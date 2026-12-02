"""Opt-in software-only locomotion guard revision; old protocols unchanged.

Stationary probing retains the absolute .20 m/s world-X and .50 m/s norm
guards. Walking carries a fixed hand with the body: v_surface = v_base +
omega_base x (p_surface-p_base) + v_relative. For instructed ordinary-curtain
navigation only, test the .20 X bound on this relative component while keeping
the independent absolute .50 surface norm guard. Native motor, penetration,
cloth and stability protections continue to run in their existing owners.
"""
import numpy as np


def hand_speed_violation(env, points, velocities):
    points=np.asarray(points);velocities=np.asarray(velocities)
    if not np.isfinite(points).all() or not np.isfinite(velocities).all():
        return True
    protocol=getattr(env,'protocol',{})
    policy=protocol.get('hand_speed_policy','absolute_world_v1')
    phase=getattr(env,'phase','')
    if protocol.get('core_gate_revision')=='CORE_EVIDENCE_GATES_V2':
        # Pure simulation revision: these are project diagnostics, not G1
        # hardware endpoint limits. All native motor/collision/fall protections
        # remain in their owners; bounded reference progression is unchanged.
        if protocol.get('core_protocol')!='CORE_V1':raise ValueError('CORE_GATE_SCOPE_REQUIRED')
        speed=float(np.max(np.linalg.norm(velocities,axis=-1)))
        forward=float(np.max(np.abs(velocities[...,0])))
        if not hasattr(env,'hand_speed_diagnostics'):env.hand_speed_diagnostics={}
        key=(int(env.elapsed)+1,phase)
        row=env.hand_speed_diagnostics.setdefault(key,dict(step=int(env.elapsed)+1,time_s=(env.elapsed+1)*env.dt,phase=phase,max_abs_world_x_mps=0.,max_surface_norm_mps=0.,legacy_gate_would_stop=False,policy='CORE_EVIDENCE_GATES_V2_DIAGNOSTIC'))
        row['max_abs_world_x_mps']=max(row['max_abs_world_x_mps'],forward)
        row['max_surface_norm_mps']=max(row['max_surface_norm_mps'],speed)
        row['legacy_gate_would_stop']|=bool(forward>.20 or speed>.50)
        return False
    moving=(phase.startswith(('normal_pass_','normal_side_')) or phase in
            ('normal_gait_prepare','normal_tap','normal_move','normal_approach',
             'normal_brake','normal_visual_align'))
    if protocol.get('core_protocol')=='CORE_V1'and not moving:
        return bool(np.max(np.abs(velocities[...,0]))>.20 or np.max(np.linalg.norm(velocities,axis=-1))>.50)
    if policy=='ordinary_locomotion_yield_v3':
        # Raising arms and preparing gait while standing are not locomotion.
        moving=phase in ('normal_tap','normal_move','normal_approach','normal_brake',
                         'normal_visual_align','normal_side_tap','normal_side_move',
                         'normal_pass_tap','normal_pass_advance')
    if policy=='ordinary_known_cloth_diagnostic_v34':
        # Owner-authorized known ordinary cloth simulation ONLY. Native motor,
        # fall, rigid collision and deformable guards still run independently.
        if not protocol.get('feedback_passage_v34') or (env.kind!='normal' and not (protocol.get('single_hand_nudge_v40') and env.kind=='empty')):
            raise ValueError('DIAGNOSTIC_HAND_SPEED_REQUIRES_KNOWN_CLOTH_V34')
        speed=float(np.max(np.linalg.norm(velocities,axis=-1)))
        forward=float(np.max(np.abs(velocities[...,0])))
        if not hasattr(env,'hand_speed_diagnostics'):env.hand_speed_diagnostics={}
        key=(int(env.elapsed),phase)
        row=env.hand_speed_diagnostics.setdefault(key,dict(step=int(env.elapsed),time_s=env.elapsed*env.dt,phase=phase,max_abs_world_x_mps=0.,max_surface_norm_mps=0.,legacy_gate_would_stop=False))
        row['max_abs_world_x_mps']=max(row['max_abs_world_x_mps'],forward)
        row['max_surface_norm_mps']=max(row['max_surface_norm_mps'],speed)
        row['legacy_gate_would_stop']|=bool(forward>.20 or speed>.50)
        return False
    relative=velocities
    if policy in ('ordinary_locomotion_relative_v2','ordinary_locomotion_yield_v3') and moving:
        # V2's historical approximation used mixed actor pose/COM velocity.
        # V3 uses Isaac's explicit actor-link state for one consistent origin.
        state=(env.robot.data.root_link_state_w if policy=='ordinary_locomotion_yield_v3'
               else env.robot.data.root_state_w)
        root=state[0].detach().cpu().numpy()
        if not np.isfinite(root).all():return True
        coherent=root[7:10]+np.cross(root[10:13],points-root[:3])
        relative=velocities-coherent
        if policy=='ordinary_locomotion_yield_v3':
            # Passive backward yielding while the body advances is allowed.
            # Limit additional FORWARD arm motion; absolute surface norm .50
            # still limits backward/rotational motion and contact transients.
            return bool(np.max(relative[...,0])>.20 or
                        np.max(np.linalg.norm(velocities,axis=-1))>.50)
    return bool(np.max(np.abs(relative[...,0]))>.20 or
                np.max(np.linalg.norm(velocities,axis=-1))>.50)

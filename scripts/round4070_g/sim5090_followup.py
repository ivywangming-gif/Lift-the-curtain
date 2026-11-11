"""Execute one frozen candidate action after synchronous bilateral probing.

This pilot tests locomotion and records independent outcome evidence. It never
turns a contact stop, controller failure or scene identity into BLOCKED.
"""
from pathlib import Path
import time

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write, gpu_memory
from audit_sim5090_cloth import bind_library, prepared_parts
from collision_clearance import actual_collider_min_world_x

LIBRARY = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
ACTION = {
    'id':'SIM5090_BI_RETRACT_ALIGN_ADVANCE_V3_5_PILOT',
    'candidate_lateral_offset_m':.18,'lateral_duration_s':3.,'forward_timeout_s':16.,
    'settle_s':2.,'vx_max_mps':.16,'vy_max_mps':.12,'yaw_rate_max_radps':.30,
    'root_goal_offset_from_candidate_plane_m':.50,'actual_collider_clearance_offset_m':.10,
    'followup_root_bounds_m':{'x':[-.20,1.30],'y':[-.35,.35],'z':[.60,.95]},
    'max_tilt_rad':.30,'max_root_step_x_m':.020,'native_penetration_stop_m':.005,
    'final_tilt_max_rad':.12,'final_planar_speed_max_mps':.06,
    'native_any_body_contact_stop_n':5.,'nominal_hz':200,'controller_hz':50,
    'contact_recovery_backward_mps':.05,'contact_recovery_s':1.,
    'source_of_candidate_geometry':'Frozen evaluation-only oracle, same two offsets for every condition',
    'probe_cutoff':'First coordinated STOP, before retraction and all outcome actions',
    'label_policy':'PASS requires independently verified whole-body clearance and valid recovery. '
                   'A contact stop/controller failure remains UNKNOWN absent an independent blocking proof.',
    'phase_scope':'Travel bounds apply only after completed bounded probe/retract/neutralize; stand/probe limits unchanged',
    'alignment_x_reference_m':0.,'alignment_x_feedback_per_s':1.5,
    'rigid_contact_sensor_hz':200,
    'exact_witness_bounds_m':{'y':[-.35,.35],'z':[.45,1.25]},
    'completion_stop':'Actual all-body collider min X >= candidate plane + 0.12 m, checked at 50 Hz; then settle',
    'completion_stop_margin_m':.12,
}


def command_at(t, root_position, yaw, side, plane_x, advance_started, stopped):
    from lift_curtain.control.falcon_adapter import VelocityCommand
    y_goal = ACTION['candidate_lateral_offset_m']*(1 if side=='left' else -1)
    if stopped or (advance_started is not None and (t-advance_started>=ACTION['forward_timeout_s']
            or root_position[0]>=plane_x+ACTION['root_goal_offset_from_candidate_plane_m'])):
        return VelocityCommand(walk_mode=False),'followup_settle'
    phase = 'candidate_align' if advance_started is None else 'candidate_advance'
    vx = np.clip(-1.5*root_position[0],-.16,.16) if advance_started is None else np.clip(plane_x+.50-root_position[0],0.,ACTION['vx_max_mps'])
    vy = np.clip(1.5*(y_goal-root_position[1]),-ACTION['vy_max_mps'],ACTION['vy_max_mps'])
    c,s = np.cos(yaw),np.sin(yaw)
    return VelocityCommand(vx=float(c*vx+s*vy),vy=float(-s*vx+c*vy),
        wz=float(np.clip(-yaw,-.30,.30)),walk_mode=True),phase


def execute(sim, robot, adapter, args, run_root, last_target, cloth=None, bundle=None, cloth_reference=None,
            body_sensors=(),rigid_contact_path=None):
    import torch
    import psutil
    from lift_curtain.control.falcon_contract import (
        JOINT_KP,JOINT_KD,JOINT_EFFORT_LIMIT,JOINT_VELOCITY_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER,
        OFFICIAL_TO_ISAACLAB,ISAACLAB_TO_OFFICIAL)
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    from physics_scene_builder import array
    from g1_action_contract_v2 import witness_world

    root = Path(run_root)
    library = bind_library(root,LIBRARY)
    parts = [dict(p,geometry=g) for p,g in prepared_parts(library)]
    plane = args.scene_plane_x if args.scene_id else args.obstacle_front_x if args.obstacle else .38
    contract = dict(ACTION,candidate_side=args.followup_side,candidate_plane_x_m=plane,
        native_library_sha256=sha(LIBRARY),source_sha256=sha(__file__),
        limits_source_sha256=sha(ROOT/'lift_curtain/control/falcon_contract.py'))
    write(root/'followup_action_frozen.json',contract)
    arrays = {k:[] for k in ('step','physics_time_s','q','qdot','q_cmd','pd_effort_proxy','root','body_pos','body_quat',
                             'base_ang_vel_b','base_lin_vel_b','projected_gravity_b','velocity_command','witness_pos')}
    cloth_arrays = {k:[] for k in ('step','positions','velocities')}
    events,resources,contacts = [],[],[]
    previous_target = np.asarray(last_target).copy()
    advance_started = settle_started = contact_started = None
    hard_stop = contact_stop = None
    previous_x = None
    previous_witness_x = None
    started = time.monotonic()
    maximum_tilt = 0.
    executed_steps = 0
    final_support = None
    maximum_steps = round((ACTION['lateral_duration_s']+ACTION['forward_timeout_s']+ACTION['settle_s']+1)/.005)
    for step in range(maximum_steps):
        t = step*.005
        state = adapter.make_state(robot)
        q = state.joint_pos[np.asarray(ISAACLAB_TO_OFFICIAL)]
        dq = state.joint_vel[np.asarray(ISAACLAB_TO_OFFICIAL)]
        pd = JOINT_KP*(previous_target[np.asarray(ISAACLAB_TO_OFFICIAL)]-q)-JOINT_KD*dq
        tilt = float(np.arccos(np.clip(-state.projected_gravity_b[2],-1.,1.)))
        maximum_tilt = max(maximum_tilt,tilt)
        w,x,y,z = state.base_quat_w
        yaw = float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        bounds = ACTION['followup_root_bounds_m']
        body_pos = robot.data.body_link_pos_w[0].cpu().numpy().copy()
        body_quat = robot.data.body_link_quat_w[0].cpu().numpy().copy()
        witness = witness_world(dict(body_positions_world=body_pos,body_quaternions_wxyz=body_quat),library['action_witness'])
        if not all(np.isfinite(a).all() for a in (q,dq,pd,state.base_pos_w)):
            hard_stop = 'FOLLOWUP_NONFINITE'
        elif np.any(q<JOINT_POS_LOWER-.005) or np.any(q>JOINT_POS_UPPER+.005):
            hard_stop = 'FOLLOWUP_JOINT_POSITION_LIMIT'
        elif np.any(abs(dq)>JOINT_VELOCITY_LIMIT+.01):
            hard_stop = 'FOLLOWUP_JOINT_VELOCITY_LIMIT'
        elif np.any(abs(pd)>JOINT_EFFORT_LIMIT+.01):
            hard_stop = 'FOLLOWUP_PD_EFFORT_LIMIT'
        elif tilt>ACTION['max_tilt_rad']:
            hard_stop = 'FOLLOWUP_STABILITY_LIMIT'
        elif any(not bounds[axis][0]<=state.base_pos_w[i]<=bounds[axis][1] for i,axis in enumerate('xyz')):
            hard_stop = 'FOLLOWUP_TRAVEL_BOUNDS'
        elif previous_x is not None and abs(state.base_pos_w[0]-previous_x)>.020:
            hard_stop = 'FOLLOWUP_DISCRETE_STEP_LIMIT'
        elif not -.35<=witness[1]<=.35 or not .45<=witness[2]<=1.25:
            hard_stop = 'FOLLOWUP_EXACT_WITNESS_TUBE_LIMIT'
        elif previous_witness_x is not None and abs(witness[0]-previous_witness_x)>.020:
            hard_stop = 'FOLLOWUP_WITNESS_DISCRETE_STEP_LIMIT'
        previous_x = float(state.base_pos_w[0])
        previous_witness_x = float(witness[0])
        if step%200==0:
            sample = dict(step=step,gpu_mib=gpu_memory(),rss_mib=psutil.Process().memory_info().rss/1024**2,
                available_ram_mib=psutil.virtual_memory().available/1024**2)
            resources.append(sample)
            print('FOLLOWUP_STEP',step,'position',state.base_pos_w.tolist(),'stop',hard_stop or contact_stop,flush=True)
            if sample['gpu_mib']>=24576 or sample['rss_mib']>=36864 or sample['available_ram_mib']<4096:
                hard_stop = 'GLOBAL_RESOURCE_LIMIT'
            elif time.monotonic()-started>300.:
                hard_stop = 'FOLLOWUP_WALL_TIME_LIMIT'
        headers,data = get_physx_simulation_interface().get_contact_report()
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(p)) for p in (header.actor0,header.actor1)]
            if not any('/World/Bimanual/' in p or p=='/World/SafetyObstacle' for p in actors):
                continue
            values = [data[i] for i in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data)]
            sep = min((float(c.separation) for c in values),default=0.)
            force = sum(float(np.linalg.norm(np.asarray(c.impulse))) for c in values)/.005
            contacts.append(dict(step=step,actors=actors,minimum_separation_m=sep,impulse_over_dt_n=force))
            if sep<-.005:
                hard_stop = 'FOLLOWUP_NATIVE_PENETRATION_5MM'
            if force>ACTION['native_any_body_contact_stop_n']:
                contact_stop = 'FOLLOWUP_NATIVE_OBSTACLE_CONTACT_STOP'
        if rigid_contact_path is not None:
            for name,sensor in body_sensors:
                sensor.update(.005,force_recompute=True)
                normal,_,_,separations,counts,starts = sensor.contact_physx_view.get_contact_data(dt=.005)
                indices = [i for count,start in zip(counts.cpu().numpy().ravel(),starts.cpu().numpy().ravel())
                    for i in range(int(start),int(start+count))]
                if not indices:
                    continue
                sep = float(separations.cpu().numpy().ravel()[indices].min())
                force = float(abs(normal.cpu().numpy().ravel()[indices]).sum())
                contacts.append(dict(step=step,actors=[name,rigid_contact_path],minimum_separation_m=sep,
                    impulse_over_dt_n=force,source='Native PhysX RigidContactView'))
                if sep<-.005:
                    hard_stop = 'FOLLOWUP_NATIVE_PENETRATION_5MM'
                if force>ACTION['native_any_body_contact_stop_n']:
                    contact_stop = 'FOLLOWUP_NATIVE_OBSTACLE_CONTACT_STOP'
        if advance_started is None and t>=3.:
            advance_started = t
        if advance_started is not None and settle_started is None and step%4==0:
            support = actual_collider_min_world_x(parts,body_pos,body_quat,
                expected_body_indices=library['expected_collision_body_indices'])
            if support['min_world_x_m']>=plane+ACTION['completion_stop_margin_m']:
                settle_started = t
                events.append(dict(step=step,phase='followup_settle',reason='ACTUAL_ALL_BODY_CLEARANCE',
                    actual_min_x_m=support['min_world_x_m']))
        command,phase = command_at(t,state.base_pos_w,yaw,args.followup_side,plane,advance_started,
            bool(contact_stop or settle_started is not None))
        if contact_stop and contact_started is None:
            contact_started = t
            events.append(dict(step=step,phase='followup_contact_stop',reason=contact_stop))
        if contact_started is not None and t-contact_started<ACTION['contact_recovery_s']:
            from lift_curtain.control.falcon_adapter import VelocityCommand
            speed = ACTION['contact_recovery_backward_mps']
            command = VelocityCommand(vx=float(-np.cos(yaw)*speed),vy=float(np.sin(yaw)*speed),
                wz=float(np.clip(-yaw,-.30,.30)),walk_mode=True)
            phase = 'followup_contact_retract'
        if phase=='followup_settle' and settle_started is None:
            settle_started = t
            events.append(dict(step=step,phase=phase,reason=contact_stop or 'FROZEN_GOAL_OR_TIMEOUT'))
        if step%4==0 and not hard_stop:
            previous_target = adapter.compute_target(state,command,np.zeros(14,np.float32))
        values = dict(step=step,physics_time_s=sim.current_time,q=q,qdot=dq,q_cmd=previous_target[np.asarray(ISAACLAB_TO_OFFICIAL)],
            pd_effort_proxy=pd,root=np.r_[state.base_pos_w,state.base_quat_w],
            body_pos=body_pos,body_quat=body_quat,witness_pos=witness,
            base_ang_vel_b=state.base_ang_vel_b,base_lin_vel_b=state.base_lin_vel_b,projected_gravity_b=state.projected_gravity_b,
            velocity_command=[command.vx,command.vy,command.wz])
        for key,value in values.items():
            arrays[key].append(np.asarray(value).copy())
        if hard_stop:
            events.append(dict(step=step,phase='HARD_STOP',reason=hard_stop,root=state.base_pos_w.tolist(),
                q=q.tolist(),qdot=dq.tolist(),pd_effort_proxy=pd.tolist()))
            break
        if cloth is not None:
            nodes = array(cloth.get_nodal_positions()[0])[0].copy()
            node_velocity = array(cloth.get_nodal_velocities())[0].copy()
            for key,value in (('step',step),('positions',nodes),('velocities',node_velocity)):
                cloth_arrays[key].append(np.asarray(value).copy())
            if (not np.isfinite(nodes).all() or not np.isfinite(node_velocity).all()
                    or np.linalg.norm(node_velocity,axis=1).max()>5.):
                hard_stop = 'FOLLOWUP_CLOTH_NUMERICAL_LIMIT'
                break
            if step%4==0 and (bundle.max_neighbor_stretch(nodes,cloth_reference)>4.
                    or max(bundle.constraint_drifts(nodes,cloth_reference))>.02):
                hard_stop = 'FOLLOWUP_CLOTH_STRETCH_OR_ATTACHMENT_LIMIT'
                break
        if settle_started is not None and t-settle_started>=2.:
            final_support = actual_collider_min_world_x(parts,values['body_pos'],values['body_quat'],
                expected_body_indices=library['expected_collision_body_indices'])
            break
        robot.set_joint_position_target(torch.as_tensor(previous_target,device=sim.device).unsqueeze(0))
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(.005)
        executed_steps += 1
    np.savez_compressed(root/'followup_synchronized_bilateral.npz',**{k:np.asarray(v) for k,v in arrays.items()})
    if cloth is not None:
        np.savez_compressed(root/'followup_synchronized_cloth.npz',**{k:np.asarray(v) for k,v in cloth_arrays.items()})
    write(root/'followup_events.json',events)
    write(root/'followup_resources.json',resources)
    write(root/'followup_native_contacts.json',contacts)
    finite_settle = bool(settle_started is not None and not hard_stop and final_support is not None)
    planar_speed = float(np.linalg.norm(state.base_lin_vel_b[:2]))
    cleared = bool(final_support and final_support['min_world_x_m']>=plane+.10)
    result = dict(schema='round4070-g.sim5090.followup.v3',action=contract,hard_stop=hard_stop,
        status='ACTION_EXECUTED_PENDING_INDEPENDENT_AUDIT' if finite_settle else 'TECHNICAL_FAILURE',
        contact_stop=contact_stop,recorded_state_samples=len(arrays['step']),actual_physics_steps=executed_steps,max_tilt_rad=maximum_tilt,
        final_root=state.base_pos_w.tolist(),final_planar_speed_mps=planar_speed,settle_completed=finite_settle,
        whole_body_clearance_observed=cleared,actual_collider_support=final_support,
        label='LABEL_UNKNOWN',learning_admitted=False,
        reason='Outcome remains separate from probe; native/cloth and recovery audit required. Contact refusal alone is not BLOCKED.')
    write(root/'followup_result.json',result)
    print('FOLLOWUP_RESULT',result['status'],hard_stop,'cleared',cleared,'root',result['final_root'],flush=True)
    return result

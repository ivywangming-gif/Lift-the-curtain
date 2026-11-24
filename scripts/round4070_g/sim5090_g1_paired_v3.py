"""SIM5090 V3 common continuous probe followed by paired actual outcomes.

Only static supports/walls are supported. Explicit state readback is verified;
unexposed PhysX solver/warm-start state is not claimed to be serialized.
"""
import copy
import os
from pathlib import Path
import shutil

import numpy as np

from run_sim5090_v1 import read, sha, write
import sim5090_g1_continuous_v3 as worker
import sim5090_followup as followup

EXECUTE = followup.execute
RUN = worker.run
CONTRACT = dict(id='SIM5090_V3_CONTINUOUS_PROBE_EXPLICIT_BRANCH_V1',
    maximum_body_position_restore_error_m=1e-5,maximum_body_quaternion_restore_error=1e-5,
    maximum_q_restore_error_rad=1e-6,maximum_qdot_restore_error_radps=1e-6,
    maximum_root_state_restore_error=1e-5,maximum_cloth_restore_error=1e-6,
    physics_clock='Monotonic native clock is preserved; branch reset gaps are recorded, never retimed',
    scope='One synchronous bilateral history; separate left/right physical action outcomes after explicit '
        'state restoration after a continuous fixed-world-plane probe. Native solver warm starts/internal RNG are not serialized. Failed restoration '
        'or physical checks invalidate the affected branch; no stitching of independent hand trials.')


def link_file(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    os.link(source,target)


def paired_execute(sim,robot,adapter,args,run_root,last_target,**kw):
    import torch
    from physics_scene_builder import array
    root = Path(run_root)
    bundle,cloth = kw.get('bundle'),kw.get('cloth')
    if args.scene_id and args.scene_id.startswith(('BI_F_','BI_G_')):
        raise ValueError('Explicit branch V1 excludes moving support and door scene families')
    if bundle is not None and bundle.dynamic_bodies:
        raise ValueError('Explicit branch V1 excludes moving supports and doors')
    q,dq = robot.data.joint_pos.clone(),robot.data.joint_vel.clone()
    root_state = robot.data.root_state_w.clone()
    body = robot.data.body_link_pose_w.clone()
    control = {k:copy.deepcopy(getattr(adapter,k)) for k in
        ('history','previous_action','last_observation','evaluation_count')}
    nodes = array(cloth.get_nodal_positions()[0]).copy() if cloth is not None else None
    velocities = array(cloth.get_nodal_velocities()).copy() if cloth is not None else None
    snapshot = dict(q=q.cpu().numpy(),qdot=dq.cpu().numpy(),root=root_state.cpu().numpy(),
        body_link_pose=body.cpu().numpy(),target=np.array(last_target),
        falcon_history=control['history'].frames,previous_action=control['previous_action'],
        last_observation=control['last_observation'],evaluation_count=control['evaluation_count'],
        physics_time_s=float(sim.current_time))
    if cloth is not None:
        snapshot.update(cloth_positions=nodes,cloth_velocities=velocities)
    np.savez_compressed(root/'paired_explicit_state_v1.npz',**snapshot)
    branches = {}
    for side in ('left','right'):
        branch = root/'candidate_branches'/side
        branch.mkdir(parents=True,exist_ok=False)
        for source in root.iterdir():
            if source.is_file() and source.name not in ('run_config.json','paired_execution.json'):
                link_file(source,branch/source.name)
        for source in (root/'source_snapshot').rglob('*'):
            if source.is_file():
                link_file(source,branch/'source_snapshot'/source.relative_to(root/'source_snapshot'))
        config = read(root/'run_config.json')
        config.update(followup_side=side,shared_probe_parent=str(root),
            shared_probe_config_sha256=sha(root/'run_config.json'),paired_contract=CONTRACT)
        write(branch/'run_config.json',config)
        robot.write_root_state_to_sim(root_state.clone())
        robot.write_joint_state_to_sim(q.clone(),dq.clone())
        robot.set_joint_position_target(torch.as_tensor(last_target,device=sim.device).unsqueeze(0))
        robot.write_data_to_sim()
        if cloth is not None:
            offset = 0
            for part,count in zip(cloth.parts,cloth.counts):
                part.set_nodal_positions(nodes[:,offset:offset+count])
                offset += count
            cloth.set_nodal_velocities(velocities)
        for key,value in control.items():
            setattr(adapter,key,copy.deepcopy(value))
        sim.physics_sim_view.update_articulations_kinematic()
        robot.update(.005)
        for _,sensor in kw.get('body_sensors',()):
            sensor.reset()
        now_body = robot.data.body_link_pose_w
        errors = dict(q=float((robot.data.joint_pos-q).abs().max()),
            qdot=float((robot.data.joint_vel-dq).abs().max()),
            root=float((robot.data.root_state_w-root_state).abs().max()),
            body_position=float((now_body[:,:,:3]-body[:,:,:3]).abs().max()),
            body_quaternion=float(torch.minimum((now_body[:,:,3:]-body[:,:,3:]).abs().amax(-1),
                (now_body[:,:,3:]+body[:,:,3:]).abs().amax(-1)).max()),
            cloth_positions=float(abs(array(cloth.get_nodal_positions()[0])-nodes).max()) if cloth is not None else 0.,
            cloth_velocities=float(abs(array(cloth.get_nodal_velocities())-velocities).max()) if cloth is not None else 0.)
        checks = dict(q=errors['q']<=1e-6,qdot=errors['qdot']<=1e-6,root=errors['root']<=1e-5,
            body_position=errors['body_position']<=1e-5,body_quaternion=errors['body_quaternion']<=1e-5,
            cloth_positions=errors['cloth_positions']<=1e-6,cloth_velocities=errors['cloth_velocities']<=1e-6,
            falcon_history=np.array_equal(adapter.history.frames,control['history'].frames),
            previous_action=np.array_equal(adapter.previous_action,control['previous_action']))
        write(branch/'state_restore_v1.json',dict(contract=CONTRACT,errors=errors,checks=checks,
            status='EXPLICIT_STATE_MATCHED' if all(checks.values()) else 'RESTORE_FAILED',
            actual_branch_start_physics_time_s=float(sim.current_time),
            shared_probe_snapshot_sha256=sha(root/'paired_explicit_state_v1.npz'),
            source_sha256=sha(__file__)))
        if not all(checks.values()):
            branches[side] = dict(status='RESTORE_FAILED',hard_stop='EXPLICIT_STATE_RESTORE_FAILED')
            print('PAIRED_RESTORE_FAILED',side,errors,flush=True)
            break
        chosen = copy.copy(args)
        chosen.followup_side = side
        result = EXECUTE(sim,robot,adapter,chosen,branch,last_target,**kw)
        branches[side] = {k:v for k,v in result.items() if k!='action'}
        print('PAIRED_BRANCH_RESULT',side,branches[side],flush=True)
        if result.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT':
            break
    write(root/'paired_execution.json',dict(contract=CONTRACT,branches=branches,
        snapshot_sha256=sha(root/'paired_explicit_state_v1.npz'),source_sha256=sha(__file__)))
    left_path = root/'candidate_branches/left/followup_synchronized_bilateral.npz'
    if left_path.exists():
        for side in branches:
            link_file(left_path,root/'candidate_branches'/side/'shared_probe_terminal_body.npz')
    failure = next((r['hard_stop'] for r in branches.values() if r.get('hard_stop')),None)
    return dict(status='TECHNICAL_FAILURE' if failure else 'PAIRED_ACTIONS_EXECUTED_PENDING_AUDIT',hard_stop=failure)


def run(args):
    if args.followup_side!='left':
        raise ValueError('Paired entry requires --followup-side left; it executes both explicit branches')
    root = Path(args.run_root)
    shutil.copyfile(__file__,root/'source_snapshot'/Path(__file__).name)
    write(root/'paired_contract_v1.json',dict(CONTRACT,source_sha256=sha(__file__)))
    result = RUN(args)
    if (root/'paired_execution.json').exists():
        for side,branch_result in read(root/'paired_execution.json')['branches'].items():
            branch = root/'candidate_branches'/side
            write(branch/'summary.json',dict(result,shared_probe_parent_summary_sha256=sha(root/'summary.json'),
                followup_status=branch_result['status'],followup_hard_stop=branch_result.get('hard_stop'),
                summary_scope='Shared actual probe summary plus this branch outcome; inspect branch raw states'))
    return result


if __name__=='__main__':
    worker.run = run
    followup.execute = paired_execute
    worker.main()

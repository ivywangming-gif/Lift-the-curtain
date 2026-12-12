"""Native Isaac 5.1 FALCON capability evaluation and actor PPO adaptation.

No traversability network, hardware interface, or legacy acquisition queue is
invoked. Stage 1 is free-space tracking with optional wrist perturbations.
Contact curriculum is gated separately; free-space reward is not passage proof.
"""
from __future__ import annotations

import argparse
from recovery_lock import lock_exclusive
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
SOURCE = Path('/home/ivy/robotics/FALCON-original')
STOP = False


def resources():
    import psutil
    import shutil
    import subprocess
    used = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
        '--format=csv,noheader,nounits'], text=True).strip().splitlines()[0])
    r = dict(gpu_mib=used, rss_mib=psutil.Process().memory_info().rss / 1024**2,
        available_ram_mib=psutil.virtual_memory().available / 1024**2,
        disk_gib=shutil.disk_usage(ROOT).free / 1024**3)
    if used > 24576 or r['rss_mib'] > 36864 or r['available_ram_mib'] < 4096 or r['disk_gib'] < 80:
        raise RuntimeError('GLOBAL_RESOURCE_LIMIT: ' + str(r))
    return r


class NativeSkills:
    def __init__(self, args):
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
        from isaacsim.core.utils.stage import get_current_stage, save_stage
        from pxr import UsdGeom, Usd, UsdPhysics, PhysxSchema, PhysicsSchemaTools
        from lift_curtain.control.falcon_contract import (
            DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
            ISAACLAB_TO_OFFICIAL, JOINT_KP, JOINT_KD, JOINT_EFFORT_LIMIT,
            JOINT_VELOCITY_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER,
        )
        from lift_curtain.control.falcon_adapter import FalconAdapter
        self.torch = torch
        self.args = args
        if args.bent_seed:
            self.bent_reference = read(args.bent_seed)
        self.n = args.num_envs
        self.device = 'cuda:0'
        self.dt=args.physics_dt
        self.decimation=round(.02/self.dt)
        self.record_stride=round(.1/self.dt)
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=self.dt, render_interval=self.decimation, device=self.device, enable_scene_query_support=True,
            physics_prim_path='/World/PhysicsScene'))
        sim_utils.GroundPlaneCfg().func('/World/Ground', sim_utils.GroundPlaneCfg())
        stage = get_current_stage()
        for i in range(self.n):
            UsdGeom.Xform.Define(stage, f'/World/envs/env_{i}')
        asset = Path(os.environ.get('LTC_G1_USD', ROOT / 'external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd'))
        actuator = ImplicitActuatorCfg if args.actuator_mode == 'implicit' else IdealPDActuatorCfg
        self.robot = Articulation(ArticulationCfg(
            prim_path='/World/envs/env_.*/Robot',
            spawn=sim_utils.UsdFileCfg(usd_path=str(asset), activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                    retain_accelerations=True, max_depenetration_velocity=.5),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=False,
                    enabled_self_collisions=True, solver_position_iteration_count=args.solver_position_iterations,
                    solver_velocity_iteration_count=args.solver_velocity_iterations)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., .8),
                joint_pos=dict(zip(OFFICIAL_POLICY_JOINT_ORDER, map(float, DEFAULT_JOINT_POS))),
                joint_vel={'.*': 0.}),
            actuators={name: actuator(joint_names_expr=[name],
                effort_limit=float(JOINT_EFFORT_LIMIT[i]), effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i])*args.sim_velocity_scale,
                stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i]))
                for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}))
        self.build_task(stage)
        self.closure_foot_sensor = None
        if getattr(self, 'protocol', {}).get('infrastructure_closure_foot_tensor'):
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            self.closure_foot_sensor = ContactSensor(ContactSensorCfg(
                prim_path='/World/envs/env_.*/Robot/.*ankle_roll_link',
                update_period=0., history_length=1, track_air_time=True))
        self.recovery_hand_sensor = None
        if getattr(self,'protocol',{}).get('recovery_trace_v1'):
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            # Normal force summed over rigid contacts per link. Offline only.
            self.recovery_hand_sensor = ContactSensor(ContactSensorCfg(
                prim_path='/World/envs/env_.*/Robot/.*rubber_hand',
                update_period=0., history_length=1))
        self.contact_count = 0
        self.minimum_contact_separation = 0.
        self.contact_violations = {}
        self.closure_foot_contact_ticks = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs'), Usd.TraverseInstanceProxies()):
            if not prim.IsInstanceProxy() and (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        def contact(headers, data):
            import re
            for header in headers:
                actors=[str(PhysicsSchemaTools.intToSdfPath(a)) for a in (header.actor0,header.actor1)]
                for j in range(header.contact_data_offset,header.contact_data_offset+header.num_contact_data):
                    self.contact_count += 1
                    separation=float(data[j].separation)
                    self.minimum_contact_separation=min(self.minimum_contact_separation,separation)
                    if getattr(self,'protocol',{}).get('infrastructure_closure_diagnostics'):
                        for side in ('left','right'):
                            if any(side+'_ankle_roll_link' in actor for actor in actors) and any('/Ground' in actor for actor in actors):
                                tick=self.closure_foot_contact_ticks.setdefault(getattr(self,'elapsed',0)+1,{})
                                entry=tick.setdefault(side,dict(points=0,impulse=[0.,0.,0.],minimum_separation_m=0.))
                                entry['points']+=1
                                entry['minimum_separation_m']=min(entry['minimum_separation_m'],separation)
                                if hasattr(data[j],'impulse'):
                                    entry['impulse']=(np.asarray(entry['impulse'])+np.asarray(data[j].impulse)).tolist()
                    if separation < -.005:
                        for actor in actors:
                            match=re.search(r'/env_(\d+)/',actor)
                            if match:
                                self.contact_violations[int(match.group(1))]=dict(
                                    reason='NATIVE_CONTACT_PENETRATION_5MM',actors=actors,separation_m=separation)
        from omni.physx import get_physx_simulation_interface
        self.contact_subscription=get_physx_simulation_interface().subscribe_contact_report_events(contact)
        self.sim.reset()
        FalconAdapter.validate_articulation(self.robot)
        solver_readback=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/envs'),Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                position=prim.GetAttribute('physxArticulation:solverPositionIterationCount').Get()
                velocity=prim.GetAttribute('physxArticulation:solverVelocityIterationCount').Get()
                if position!=args.solver_position_iterations or velocity!=args.solver_velocity_iterations:
                    raise RuntimeError('ACTUAL_SOLVER_PARAMETER_READBACK_MISMATCH')
                solver_readback.append(dict(path=str(prim.GetPath()),position=position,velocity=velocity))
        if len(solver_readback)!=self.n:
            raise RuntimeError('ACTUAL_ARTICULATION_SOLVER_COVERAGE_MISMATCH')
        write(args.run_root/'solver_parameter_readback.json',solver_readback)
        from physics_native_bind import query_native_inventory
        if os.environ.get("LTC_CALIBRATION_VERIFIER"):
            # Run the exact archived verifier bound to the Windows V3 library.
            import importlib.util
            path = Path(os.environ["LTC_CALIBRATION_VERIFIER"])
            if sha(path) != "45ecac9c37d4e350f57bff7aee687a5a0902cac1bac94ab80d592e262b0ce218":
                raise RuntimeError("UNRECOGNIZED_CALIBRATION_VERIFIER")
            spec = importlib.util.spec_from_file_location("archived_verifier", path)
            verifier = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(verifier)
            query_native_inventory = verifier.query_native_inventory
        from audit_sim5090_cloth import bind_library
        write(args.run_root/'native_body_inventory.json', query_native_inventory(stage, self.robot))
        layers={str(Path(l.realPath)):sha(l.realPath) for l in stage.GetUsedLayers() if l.realPath and Path(l.realPath).is_file()}
        write(args.run_root/'asset_evidence.json',dict(layer_hashes=layers))
        library_path=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
        library=bind_library(args.run_root,library_path)
        vertices,vertex_body,centers,center_body,axes,radii,half_heights=[],[],[],[],[],[],[]
        for part in library['parts']:
            if part['type']=='convex':
                vertices.extend(part['vertices_body_m'])
                vertex_body.extend([part['body_index']]*len(part['vertices_body_m']))
            else:
                centers.append(part['center_body_m']);center_body.append(part['body_index'])
                axes.append(part.get('axis_body',[0.,0.,1.]))
                radii.append(part['radius_m']);half_heights.append(part.get('half_height_m',0.))
        tensor=lambda value,dtype=torch.float32:torch.tensor(value,device=self.device,dtype=dtype)
        self.ground_vertices=tensor(vertices)
        self.ground_vertex_body=tensor(vertex_body,torch.long)
        self.ground_centers=tensor(centers)
        self.ground_center_body=tensor(center_body,torch.long)
        self.ground_axes=tensor(axes)
        self.ground_radii=tensor(radii)
        self.ground_half_heights=tensor(half_heights)
        self.minimum_native_ground_support=0.
        self.ground_failure_events=[]
        write(args.run_root/'ground_guard_binding.json',dict(library_sha256=sha(library_path),
            expected_collision_body_indices=library['expected_collision_body_indices'],
            ground_z_m=0.,penetration_tolerance_m=.005,
            evidence='Verified native convex support and analytic sphere/cylinder support; independent of contact callback availability'))
        # Physical inertia randomization is separate from initial-condition seeds.
        masses = self.robot.root_physx_view.get_masses().clone()
        inertias = self.robot.root_physx_view.get_inertias().clone()
        if args.robot_mass_scale != 1.:
            ids = torch.arange(self.n, dtype=torch.int, device='cpu')
            self.robot.root_physx_view.set_masses(masses*args.robot_mass_scale, ids)
            self.robot.root_physx_view.set_inertias(inertias*args.robot_mass_scale, ids)
        actual_masses = self.robot.root_physx_view.get_masses()
        if not torch.allclose(actual_masses, masses*args.robot_mass_scale, atol=1.e-6, rtol=1.e-6):
            raise RuntimeError('PHYSICAL_MASS_RANDOMIZATION_READBACK_FAILED')
        self.to_isaac = list(OFFICIAL_TO_ISAACLAB)
        self.to_official = list(ISAACLAB_TO_OFFICIAL)
        self.official_joint_names = OFFICIAL_POLICY_JOINT_ORDER
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.lo = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.hi = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.vlim = torch.tensor(JOINT_VELOCITY_LIMIT, device=self.device)
        expected_sim_limits=self.vlim[torch.tensor(self.to_isaac,device=self.device)]*args.sim_velocity_scale
        actual_sim_limits=self.robot.root_physx_view.get_dof_max_velocities().to(self.device)
        if not torch.allclose(actual_sim_limits,expected_sim_limits[None],atol=1.e-4,rtol=1.e-5):
            raise RuntimeError('NATIVE_MOTOR_SPEED_LIMIT_READBACK_MISMATCH')
        write(args.run_root/'native_motor_limit_readback.json',dict(
            scale=args.sim_velocity_scale,actual_joint_speed_limits_isaac=actual_sim_limits.cpu().tolist(),
            original_guard_limits_official=self.vlim.cpu().tolist()))
        self.elim = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device)
        self.kp = torch.tensor(JOINT_KP, device=self.device)
        self.kd = torch.tensor(JOINT_KD, device=self.device)
        self.origins = torch.zeros((self.n, 3), device=self.device)
        self.origins[:, 1] = torch.arange(self.n, device=self.device) * 5.
        self.hands = [self.robot.body_names.index(s + '_rubber_hand') for s in ('left', 'right')]
        self.torso = self.robot.body_names.index('torso_link')
        self.history = torch.zeros((self.n, 5, 115), device=self.device)
        self.warm_history_pending=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        self.initial_pose=None
        if args.initial_pose:
            self.initial_pose=read(args.initial_pose)
            for name,digest in self.initial_pose['source_sha256'].items():
                if sha(Path(name))!=digest:
                    raise RuntimeError('STANDING_INITIAL_POSE_SOURCE_CHANGED')
            if self.initial_pose['schema']!='SIM5090_RECORDED_STANDING_INITIALIZATION_V1':
                raise RuntimeError('UNSUPPORTED_STANDING_INITIALIZATION')
            if self.initial_pose['joint_names']!=list(self.robot.joint_names):
                raise RuntimeError('STANDING_INITIAL_POSE_JOINT_ORDER_CHANGED')
            write(args.run_root/'initial_pose_provenance.json',dict(
                path=str(args.initial_pose),sha256=sha(args.initial_pose),
                initialization='Recorded stable stance with curriculum x/y relocation; new physics episode, not mid-state PhysX restoration',
                history='Five copies of the current legal observation; action history derived from recorded bounded command, not claimed original latent state'))
        self.previous_action = torch.zeros((self.n, 29), device=self.device)
        self.upper = torch.zeros((self.n, 14), device=self.device)
        self.age = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.elapsed = 0
        # Baseline factorial: height x shoulder pitch, then repeats/perturbations.
        self.heights = torch.tensor([(.75, .80, .85)[i % 3] for i in range(self.n)], device=self.device)
        if args.mode == 'train' or args.fixed_height:
            self.heights[:] = args.height
        self.pitches = torch.tensor([-1.0 if (i // 3) % 2 == 0 else -1.25 for i in range(self.n)], device=self.device)
        self.target = self.default.repeat(self.n, 1)
        self.body_ref = torch.zeros((self.n, 2, 3), device=self.device)
        self.last_hand_vel = torch.zeros_like(self.body_ref)
        self.last_hand_pos = torch.zeros_like(self.body_ref)
        self.last_command = torch.zeros((self.n, 3), device=self.device)
        self.lateral_start_x = torch.zeros(self.n, device=self.device)
        self.lateral_started = torch.zeros(self.n,dtype=torch.bool,device=self.device)
        self.goal_integral=torch.zeros((self.n,2),device=self.device)
        self.goal_reached=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        self.failures = []
        self.joint_failure_events = []
        self.hand_motion_peaks=torch.zeros((self.n,2),device=self.device)
        self.episode_results = []
        self.samples = []
        self.record = []
        self.initial_ref = None
        self.reset(torch.arange(self.n, device=self.device))
        # Export the native layer directly. save_stage() waits for a GUI update
        # while the headless application is not rendering in this backend.
        stage.GetRootLayer().Export(str(args.run_root / 'scene.usd'))
        write(args.run_root / 'native_contract.json', dict(
            asset_sha256=sha(asset), joint_names=list(self.robot.joint_names),
            body_names=list(self.robot.body_names), actuated_finger_dofs=[],
            hand_type='Fixed rubber palms, no independent finger/grasp DOFs',
            actor_input='Frozen FALCON 115D frame, 5-frame history, no cloth truth',
            actuator=args.actuator_mode + ' PD, original gains and physical caps',
            physics_dt=self.dt, policy_dt=.02, self_collision=True,
            actual_robot_mass_scale=args.robot_mass_scale,
            simulation_motor_speed_scale=args.sim_velocity_scale,
            task_reference_rate_rad_s=.15,
            upper_target_slew_rad_s=args.upper_target_rate,
            actual_velocity_guard='Original FALCON motor limits unchanged; simulation constraint can only tighten',
            total_mass_kg=actual_masses.sum(-1).cpu().tolist(),
            height_note='0.75 is the official maximum training height; 0.80/0.85 are explicit capability extrapolation tests',
            real_hardware=False))
        self.initialize_task(stage)

    def build_task(self, stage):
        pass

    def initialize_task(self, stage):
        pass

    def task_safety(self):
        return None

    def task_reward(self):
        return self.torch.zeros(self.n, device=self.device)

    def external_forces(self):
        torch=self.torch
        forces=torch.zeros((self.n,2,3),device=self.device)
        if self.args.perturbation_n:
            t=self.age.float()*.02
            active=((t>=10)&(t<11))|((t>=16)&(t<17))
            forces[:,:,0]=-self.args.perturbation_n*active[:,None]
        return forces, False  # Legacy evidence used the native local-link frame.

    def record_physics_sample(self):
        pass

    def ground_support(self):
        torch=self.torch
        q=self.robot.data.body_link_quat_w
        q=q/q.norm(dim=-1,keepdim=True)
        w,x,y,z=q.unbind(-1)
        row=torch.stack((2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1)
        pos=self.robot.data.body_link_pos_w[:,:,2]
        convex=(row[:,self.ground_vertex_body]*self.ground_vertices).sum(-1)+pos[:,self.ground_vertex_body]
        r=row[:,self.ground_center_body]
        projected=(r*self.ground_axes).sum(-1).clamp(-1,1)
        curved=(r*self.ground_centers).sum(-1)+pos[:,self.ground_center_body]-self.ground_half_heights*projected.abs()
        curved-=self.ground_radii*torch.sqrt((1-projected.square()).clamp(min=0))
        # Sphere support is independent of its nominal axis.
        spheres=self.ground_half_heights==0
        curved[:,spheres]=(r[:,spheres]*self.ground_centers[spheres]).sum(-1)+pos[:,self.ground_center_body[spheres]]-self.ground_radii[spheres]
        cv=convex.min(-1);cu=curved.min(-1)
        self.last_ground_support_body=torch.where(cv.values<=cu.values,
            self.ground_vertex_body[cv.indices],self.ground_center_body[cu.indices])
        return torch.minimum(cv.values,cu.values)

    def reset(self, ids):
        torch = self.torch
        if not len(ids):
            return
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :3] = self.origins[ids]
        state[:, 2] = .8
        state[:, 7:] = 0
        if self.initial_pose:
            seed=torch.tensor(self.initial_pose['root_state'],device=self.device)
            state[:,2:]=seed[2:]
        self.robot.write_root_state_to_sim(state, env_ids=ids)
        q = self.default.repeat(len(ids), 1)
        dq=torch.zeros_like(q)
        if self.initial_pose:
            q=torch.tensor(self.initial_pose['q'],device=self.device)[self.to_official].repeat(len(ids),1)
            dq=torch.tensor(self.initial_pose['qdot'],device=self.device)[self.to_official].repeat(len(ids),1)
        # Different initial conditions, not independent physical configurations.
        q += (torch.rand_like(q) - .5) * .004
        self.robot.write_joint_state_to_sim(q[:, self.to_isaac], dq[:,self.to_isaac], env_ids=ids)
        self.robot.reset(ids)
        self.history[ids] = 0
        self.previous_action[ids] = 0
        self.last_command[ids] = 0
        self.lateral_started[ids] = False
        self.goal_integral[ids] = 0
        self.goal_reached[ids] = False
        self.upper[ids] = 0
        self.target[ids] = q
        if self.initial_pose:
            self.upper[ids]=torch.tensor(self.initial_pose['upper_reference'],device=self.device)
            command=torch.tensor(self.initial_pose['q_cmd'],device=self.device)[self.to_official]
            self.target[ids]=command
            self.previous_action[ids]=(command-self.default)/.25
            self.previous_action[ids,15:]=(command[15:]-self.upper[ids])/.25
            if not self.args.official_upper_residual:
                self.previous_action[ids,15:]=0
            self.warm_history_pending[ids]=True
        self.age[ids] = 0
        self.robot.set_joint_position_target(self.target[:, self.to_isaac])
        self.robot.write_data_to_sim()

    def commands(self):
        torch = self.torch
        t = self.age.float() * .02
        # Task phases are known instructions, not traversability predictions.
        desired = torch.zeros((self.n, 14), device=self.device)
        desired[:, 0] = self.pitches
        desired[:, 7] = self.pitches
        desired[:, 1] = .22
        desired[:, 8] = -.22
        desired[:, 3] = .4
        desired[:, 10] = .4
        if self.args.bent_seed:
            desired[:] = torch.as_tensor(self.bent_reference,device=self.device)
        if getattr(self.args,'arm_task','reach')=='mirrored_opening':
            desired[:,0]=-.9;desired[:,7]=-.9
            desired[:,1]=.15;desired[:,8]=-.15
            rows=torch.arange(self.n,device=self.device)
            opening=torch.where(rows%2==0,0,7)
            desired[rows,opening]=-1.2
            desired[rows,opening+1]=torch.where(opening==0,.65,-.65)
        # Retain the existing verified 0.15 rad/s reference rate.
        self.upper += (desired - self.upper).clamp(-.003, .003)
        vel = torch.zeros((self.n, 3), device=self.device)
        vel[:, 0] = torch.where((t >= 12) & (t < 18), .08, 0.)
        vel[:, 0] = torch.where((t >= 21) & (t < 26), -.06, vel[:, 0])
        # Closed-loop goal position, never a hard-coded number of steps.
        y_local = self.robot.data.root_pos_w[:, 1] - self.origins[:, 1]
        sign = torch.where(torch.arange(self.n, device=self.device) % 2 == 0, 1., -1.)
        goal_y = sign * self.args.lateral_goal
        vy = ((goal_y - y_local) * .6).clamp(-.08, .08)
        vy = torch.where((goal_y - y_local).abs() > .025, vy, 0.)
        lateral_end=self.args.episode_s-4 if self.args.goal_feedback else 38.
        lateral_phase=(t>=29)&(t<lateral_end)
        vel[:, 1] = torch.where(lateral_phase, vy, 0.)
        if self.args.goal_feedback:
            new_lateral=lateral_phase & ~self.lateral_started
            self.lateral_start_x[new_lateral]=self.robot.data.root_pos_w[new_lateral,0]
            self.lateral_started |= lateral_phase
            vel[:,0]=torch.where(lateral_phase,
                ((self.lateral_start_x-self.robot.data.root_pos_w[:,0])*.8).clamp(-.08,.08),vel[:,0])
            if self.args.goal_integral_feedback:
                error=torch.stack((self.lateral_start_x-self.robot.data.root_pos_w[:,0],goal_y-y_local),-1)
                self.goal_integral+=torch.where(lateral_phase[:,None],error*.02,0.)
                self.goal_integral.clamp_(-.25,.25)
                arrived=lateral_phase & (error.abs().max(-1).values<=.025)
                self.goal_reached &= error.abs().max(-1).values<=.05
                self.goal_reached |= arrived
                self.goal_integral[self.goal_reached]=0
                vel[:,:2]=torch.where(lateral_phase[:,None],
                    (vel[:,:2]+.25*self.goal_integral).clamp(-.08,.08),vel[:,:2])
                vel[:,:2]=torch.where((self.goal_reached&lateral_phase)[:,None],0.,vel[:,:2])
        # Body heading feedback from legal odometry; no true obstacle information.
        q = self.robot.data.root_quat_w
        yaw = torch.atan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
        vx_w, vy_w = vel[:, 0].clone(), vel[:, 1].clone()
        vel[:, 0] = torch.cos(yaw)*vx_w + torch.sin(yaw)*vy_w
        vel[:, 1] = -torch.sin(yaw)*vx_w + torch.cos(yaw)*vy_w
        moving_phase = ((t >= 12) & (t < 18)) | ((t >= 21) & (t < 26)) | lateral_phase
        if getattr(self.args, 'motion_profile', 'sequence') == 'forward_hold':
            # Matched no-cloth control for the contact curriculum.
            moving_phase = (t >= 12) & (t < self.args.episode_s-4)
            vx_w = torch.where(moving_phase, .05, 0.)
            vel[:, 0] = torch.cos(yaw)*vx_w
            vel[:, 1] = -torch.sin(yaw)*vx_w
        if self.args.goal_feedback and self.args.goal_integral_feedback:
            # Arrival means stand, including heading. A yaw-only WALK command
            # after translation stops can induce large unintended base drift.
            moving_phase &= ~(self.goal_reached & lateral_phase)
        # Tiny odometry yaw noise must not turn every nominal STOP into WALK.
        vel[:, 2] = torch.where(moving_phase & (yaw.abs() > .05), (-yaw*.5).clamp(-.12, .12), 0.)
        vel[:,:2]*=self.args.command_speed_scale
        self.command = self.last_command + (vel-self.last_command).clamp(-.004, .004)
        self.last_command = self.command.clone()
        self.goal_y = goal_y
        self.walk = ((self.command[:, :2].norm(dim=-1) > .001) | (self.command[:, 2].abs() > .001)).float()
        return self.command

    def observation(self):
        torch = self.torch
        d = self.robot.data
        self.commands()
        # Same alphabetical field ordering and scales as build_frame().
        frame = torch.cat((self.previous_action, d.root_ang_vel_b*.25,
            self.command[:, 2:3], self.heights[:, None]*2, self.command[:, :2],
            self.walk[:, None], torch.zeros((self.n, 3), device=self.device),
            d.joint_pos[:, self.to_official]-self.default,
            d.joint_vel[:, self.to_official]*.05, d.projected_gravity_b, self.upper), -1)
        self.history = torch.cat((self.history[:, 1:], frame[:, None]), 1)
        self.history[self.warm_history_pending]=frame[self.warm_history_pending,None].expand(-1,5,-1)
        self.warm_history_pending[:]=False
        return self.history.flatten(1).clone()

    def step(self, action, training=False):
        torch = self.torch
        action = action.detach()
        # Upper residual is the existing official residual-action semantics.
        # The deployed baseline supplies a zero upper residual.
        target = self.default + .25*action.clamp(-100, 100)
        residual = (.25*action[:, 15:]).clamp(-self.args.upper_residual_bound, self.args.upper_residual_bound)
        target[:, 15:] = self.upper + residual
        # Bounded continuous upper reference, even during stochastic PPO rollout.
        upper_step=self.args.upper_target_rate*.02
        target[:, 15:] = self.target[:, 15:] + (target[:, 15:]-self.target[:, 15:]).clamp(-upper_step,upper_step)
        if hasattr(self,'constrain_upper_targets'):
            target=self.constrain_upper_targets(target)
        target = torch.maximum(torch.minimum(target, self.hi), self.lo)
        if getattr(self,'protocol',{}).get('recovery_trace_v1'):
            from recovery_trace import capture_command
            capture_command(self, action, residual, target)
        self.target = target
        self.previous_action = action.clone()
        if not self.args.official_upper_residual:
            self.previous_action[:, 15:] = 0  # Established project deployment contract.
        self.robot.set_joint_position_target(target[:, self.to_isaac])
        bad = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        reason = [''] * self.n
        max_ratio = torch.zeros(self.n, device=self.device)
        max_accel = torch.zeros(self.n, device=self.device)
        max_hand_speed = torch.zeros(self.n, device=self.device)
        max_hand_normal_speed=torch.zeros(self.n,device=self.device)
        for sub in range(self.decimation):
            forces,global_frame=self.external_forces()
            t = self.age.float()*.02
            self.robot.set_external_force_and_torque(forces, torch.zeros_like(forces), body_ids=self.hands,is_global=global_frame)
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.robot.update(self.dt)
            d = self.robot.data
            q = d.joint_pos[:, self.to_official]
            dq = d.joint_vel[:, self.to_official]
            torque = d.applied_torque[:, self.to_official]
            raw = self.kp*(target-q) - self.kd*dq
            max_ratio = torch.maximum(max_ratio, (raw.abs()/self.elim).max(-1).values)
            hand_vel = d.body_link_lin_vel_w[:, self.hands]
            max_hand_speed = torch.maximum(max_hand_speed, hand_vel.norm(dim=-1).max(-1).values)
            max_hand_normal_speed=torch.maximum(max_hand_normal_speed,hand_vel[:,:,0].abs().max(-1).values)
            active=t>=10
            self.hand_motion_peaks[:,0]=torch.maximum(self.hand_motion_peaks[:,0],torch.where(active,hand_vel.norm(dim=-1).max(-1).values,0.))
            self.hand_motion_peaks[:,1]=torch.maximum(self.hand_motion_peaks[:,1],torch.where(active,hand_vel[:,:,0].abs().max(-1).values,0.))
            max_accel = torch.maximum(max_accel, ((hand_vel-self.last_hand_vel)/self.dt).norm(dim=-1).max(-1).values)
            self.last_hand_vel = hand_vel.clone()
            tilt = d.projected_gravity_b[:, :2].norm(dim=-1)
            masks = dict(NONFINITE=~torch.isfinite(q).all(-1), FALL=d.root_pos_w[:, 2] < .5,
                TILT=tilt > .30, JOINT_POSITION=((q < self.lo-.02) | (q > self.hi+.02)).any(-1),
                JOINT_VELOCITY=(dq.abs() > self.vlim*1.01).any(-1),
                APPLIED_EFFORT=(torque.abs() > self.elim*1.01).any(-1))
            joint_speed = dq.abs()/self.vlim
            for i in torch.nonzero(masks['JOINT_VELOCITY']).flatten().tolist():
                j=int(torch.argmax(joint_speed[i]))
                self.joint_failure_events.append(dict(env=i, physics_step=self.elapsed,
                    reason='JOINT_VELOCITY', joint=self.official_joint_names[j],
                    joint_velocity_rad_s=float(dq[i,j]), joint_limit_rad_s=float(self.vlim[j]),
                    speed_ratio=float(joint_speed[i,j]), phase_time_s=float(self.age[i])*.02))
            support=self.ground_support()
            self.minimum_native_ground_support=min(self.minimum_native_ground_support,float(support.min()))
            masks['NATIVE_GROUND_SUPPORT_BEYOND_5MM']=support < -.005
            for i in torch.nonzero(support < -.005).flatten().tolist():
                self.ground_failure_events.append(dict(env=i,physics_step=self.elapsed,
                    body=self.robot.body_names[int(self.last_ground_support_body[i])],
                    minimum_support_z_m=float(support[i]),joint_positions_official=q[i].cpu().tolist(),
                    joint_velocities_official=dq[i].cpu().tolist()))
            contact_mask=torch.tensor([i in self.contact_violations for i in range(self.n)],device=self.device)
            masks['NATIVE_CONTACT_PENETRATION_5MM']=contact_mask
            for label, mask in masks.items():
                for i in torch.nonzero(mask & ~bad).flatten().tolist():
                    reason[i] = label
                bad |= mask
            task_failure = self.task_safety()
            if task_failure:
                # A task may identify only the affected parallel environments.
                # Existing string-returning tasks retain their all-batch stop.
                task_masks = task_failure if isinstance(task_failure, dict) else {task_failure: torch.ones_like(bad)}
                for label, mask in task_masks.items():
                    for i in torch.nonzero(mask & ~bad).flatten().tolist():
                        reason[i] = label
                    bad |= mask
            self.elapsed += 1
            self.record_physics_sample()
            if self.args.record and self.elapsed % self.record_stride == 0:
                self.record.append(dict(t=self.elapsed*self.dt,
                    root=d.root_state_w.detach().cpu().numpy().copy(),
                    q=d.joint_pos.detach().cpu().numpy().copy(),
                    qdot=d.joint_vel.detach().cpu().numpy().copy(),
                    q_cmd=self.target[:, self.to_isaac].detach().cpu().numpy().copy(),
                    applied_torque=d.applied_torque.detach().cpu().numpy().copy(),
                    base_command=self.command.detach().cpu().numpy().copy(),
                    projected_gravity=d.projected_gravity_b.detach().cpu().numpy().copy(),
                    body=d.body_link_state_w.detach().cpu().numpy().copy()))
            if bad.any():
                break  # Stop at this physics sample; no extra unsafe substeps.
        self.age += 1
        d = self.robot.data
        pos = d.body_pos_w[:, self.hands]
        local = pos-d.root_pos_w[:, None]
        t = self.age.float()*.02
        tracking = (d.joint_pos[:, self.to_official][:, 15:]-self.upper).square().mean(-1)
        tilt = d.projected_gravity_b[:, :2].square().sum(-1)
        height_error = (d.root_pos_w[:, 2]-self.heights).square()
        vel_error = (d.root_lin_vel_b[:, :2]-self.command[:, :2]).square().sum(-1)
        # Do not reward locking knees or penetration. Track task and motion quality.
        reward = (self.args.upper_tracking_weight*torch.exp(-tracking/.03) + 2*torch.exp(-height_error/.0025)
            + self.args.velocity_tracking_weight*torch.exp(-vel_error/self.args.velocity_tracking_scale) - 4*tilt
            - .003*max_accel.clamp(max=100) - .1*(max_ratio-1).clamp(min=0)
            - self.args.hand_speed_penalty*(max_hand_speed-.30).clamp(min=0).square()
            - self.args.normal_hand_speed_penalty*(max_hand_normal_speed-.15).clamp(min=0).square()
            - 20*bad.float()) + self.task_reward()
        ended = bad | (self.age >= round(self.args.episode_s/.02))
        if self.elapsed % self.record_stride == 0:
            for i in range(self.n):
                self.samples.append(dict(env=i, time_s=float(t[i]), physics_step=self.elapsed,
                    commanded_height=float(self.heights[i]), pitch=float(self.upper[i,0]),
                    pitch_right=float(self.upper[i,7]),planned_reach_pitch=float(self.pitches[i]),
                    upper_reference_q=self.upper[i].cpu().tolist(),arm_task=self.args.arm_task,
                    pelvis_height_m=float(d.root_pos_w[i, 2]),
                    knee_left_rad=float(d.joint_pos[i, self.to_official[3]]),
                    knee_right_rad=float(d.joint_pos[i, self.to_official[9]]),
                    torso_tilt_proxy=float(tilt[i].sqrt()),
                    hand_world=pos[i].cpu().tolist(), hand_relative=local[i].cpu().tolist(),
                    hand_velocity=d.body_link_lin_vel_w[i, self.hands].cpu().tolist(),
                    hand_accel_mps2=float(max_accel[i]), raw_pd_effort_ratio=float(max_ratio[i]),
                    maximum_hand_speed_over_control_mps=float(max_hand_speed[i]),
                    maximum_hand_normal_speed_over_control_mps=float(max_hand_normal_speed[i]),
                    upper_tracking_rmse_rad=float(tracking[i].sqrt()),
                    base_pos=(d.root_pos_w[i]-self.origins[i]).cpu().tolist(),
                    velocity_command=self.command[i].cpu().tolist(),
                    goal_y=float(self.goal_y[i]), lateral_error_m=float(self.goal_y[i]-(d.root_pos_w[i, 1]-self.origins[i, 1]))))
        for i in torch.nonzero(ended).flatten().tolist():
            row = dict(env=i, policy_steps=int(self.age[i]), time_s=float(t[i]),
                height=float(self.heights[i]), pitch=float(self.upper[i,0]),
                pitch_right=float(self.upper[i,7]),planned_reach_pitch=float(self.pitches[i]),
                technical_failure=reason[i] if bad[i] else None,
                completed_motion_program=not bool(bad[i]),
                final_root=(d.root_pos_w[i]-self.origins[i]).cpu().tolist(),
                lateral_error_m=float(self.goal_y[i]-(d.root_pos_w[i, 1]-self.origins[i, 1])))
            self.episode_results.append(row)
            if bad[i]:
                self.failures.append(row)
                write(self.args.run_root/'control_failure_events.json',self.failures)
                write(self.args.run_root/'joint_failure_events.json',self.joint_failure_events)
        return reward.detach(), ended, bad, reason


def save_trace(env, root):
    write(root/'native_contact_audit.json', dict(reported_contact_points=env.contact_count,
        minimum_reported_separation_m=env.minimum_contact_separation,violations=env.contact_violations,
        minimum_native_ground_support_m=env.minimum_native_ground_support,
        ground_failure_events=env.ground_failure_events,
        deep_contact_stop_m=.005,cloth_audit='Separate native triangle/body guard; callback absence does not disprove cloth contact'))
    write(root/'final_physics_state.json', dict(native_physics_steps=env.elapsed,
        control_failure_count=len(env.failures),completed_episode_records=len(env.episode_results),
        physics_midstate_restorable=False))
    write(root/'joint_failure_events.json',env.joint_failure_events)
    write(root/'hand_motion_audit.json',dict(episode_time_start_s=10.,physics_dt=env.dt,
        every_physics_step=True,peaks_per_env_norm_and_world_x_mps=env.hand_motion_peaks.cpu().tolist(),
        note='Free-space motion diagnostics; near-field cloth task retains its independent protection at every step from initialization'))
    write(root/'telemetry.json', env.samples)
    write(root/'episode_results.json', env.episode_results)
    if getattr(env,'recovery_rows',None):
        np.savez_compressed(root/'control_50hz.npz', **{
            key:np.asarray([row[key] for row in env.recovery_rows])
            for key in env.recovery_rows[0]})
        write(root/'barrier_contacts.json',env.board_contacts)
    if hasattr(env, 'save_task'):
        env.save_task()
    if env.record:
        np.savez_compressed(root/'native_states.npz',
            time=np.array([r['t'] for r in env.record]),
            root=np.stack([r['root'] for r in env.record]),
            q=np.stack([r['q'] for r in env.record]),
            qdot=np.stack([r['qdot'] for r in env.record]),
            q_cmd=np.stack([r['q_cmd'] for r in env.record]),
            applied_torque=np.stack([r['applied_torque'] for r in env.record]),
            base_command=np.stack([r['base_command'] for r in env.record]),
            projected_gravity=np.stack([r['projected_gravity'] for r in env.record]),
            body=np.stack([r['body'] for r in env.record]))


def execute(args):
    import torch
    from sim5090_falcon_skill_model import FalconSkillActor, frozen_copy, freeze_locomotion_actor, mlp, bounded_actor_step, expand_condition_input
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.monotonic()
    actor, parity = FalconSkillActor.warm_start(ROOT/'external_inputs/falcon/g1_29dof.onnx', 'cuda:0',
        zero_upper=not args.official_upper_residual)
    extra_dim=21 if args.task=='rgbd_cloth' else 0
    expand_condition_input(actor,extra_dim)
    frozen_actor = frozen_copy(actor)
    teacher = frozen_copy(actor)
    grouped=args.task in ('foundation','normal_gait')
    critic = mlp(2 if grouped else 1,575+extra_dim).to('cuda:0')
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=1.e-4)
    start_update = 0
    skill_optimizer_restored=False
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cuda:0', weights_only=False)
        if checkpoint['schema'] != 'SIM5090_FALCON_SKILL_PPO_V1':
            raise RuntimeError('Not a skill-phase FALCON checkpoint')
        weights=checkpoint['actor']
        if extra_dim and weights['lower_body.0.weight'].shape[1]==575:
            if not args.weights_only_warmstart:
                raise RuntimeError('Stage2 input expansion requires explicit actor-only warmstart')
            weights=dict(weights)
            for name in ('lower_body.0.weight','upper_body.0.weight'):
                weights[name]=torch.cat((weights[name],torch.zeros((512,extra_dim),device='cuda:0')),1)
        actor.load_state_dict(weights)
        if args.mode=='train' and not args.weights_only_warmstart:
            critic.load_state_dict(checkpoint['critic'])
        if args.freeze_lower:
            upper_parameters=freeze_locomotion_actor(actor,frozen_actor)
            teacher = frozen_copy(frozen_actor)
            optimizer = torch.optim.Adam(upper_parameters, lr=args.actor_learning_rate)
        same_optimizer_scope=bool(checkpoint.get('args',{}).get('freeze_lower',False))==args.freeze_lower
        if args.mode == 'train' and same_optimizer_scope and not args.weights_only_warmstart:
            optimizer.load_state_dict(checkpoint['optimizer'])
            critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
            torch.set_rng_state(checkpoint['torch_rng'].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng']])
            np.random.set_state(checkpoint['numpy_rng'])
            skill_optimizer_restored=True
        start_update = 0 if args.weights_only_warmstart else checkpoint['update']
    if args.freeze_lower and not args.checkpoint:
        optimizer=torch.optim.Adam(freeze_locomotion_actor(actor,frozen_actor),lr=args.actor_learning_rate)
    if args.upper_exploration_std is not None:
        with torch.no_grad():
            actor.log_std[15:]=np.log(args.upper_exploration_std)
    lower_retained=all(torch.equal(v,frozen_actor.lower_body.state_dict()[k]) for k,v in actor.lower_body.state_dict().items())
    parity.update(lower_actor_bitwise_matches_frozen=lower_retained,
        adaptation='Upper residual only; lower deterministic and frozen' if args.freeze_lower else 'Both actors trainable',
        skill_optimizer_restored=skill_optimizer_restored,
        weights_only_warmstart=args.weights_only_warmstart,
        new_critic_for_revised_reward=bool(args.weights_only_warmstart),
        skill_optimizer_reset_for_upper_only=bool(args.freeze_lower and args.checkpoint and not skill_optimizer_restored))
    write(args.run_root/'warmstart.json', parity)
    if args.task == 'normal_gait':
        if read(args.normal_gait_config).get('schema')=='PROTECTED_GAIT_UPPER_PILOT_V4':
            from sim5090_falcon_protected_gait import ProtectedGaitSkills
            env = ProtectedGaitSkills(args)
        else:
            from sim5090_falcon_normal_gait import NormalGaitSkills
            env = NormalGaitSkills(args)
    elif args.task == 'foundation':
        from sim5090_falcon_foundation import FoundationSkills
        env = FoundationSkills(args)
    elif args.task == 'foundation_contact':
        from sim5090_falcon_foundation_contact import FoundationContactSkills
        env = FoundationContactSkills(args)
    elif args.task == 'rgbd_validate':
        from sim5090_rgbd_validation import RGBDValidationSkills
        env = RGBDValidationSkills(args)
    elif args.task == 'ordinary_skills':
        from sim5090_ordinary_skills import OrdinarySkills
        if read(args.standing_protocol).get('core_protocol')=='CORE_V1':
            from sim5090_core_probe import CoreProbeSkills
            if read(args.standing_protocol).get('expa_r5_revision')=='EXPA_R5_FINAL_V1':
                from sim5090_expa_r5_worker import R5Skills as CoreProbeSkills
            env = CoreProbeSkills(args)
        elif read(args.standing_protocol).get('diagonal_contact_sweep_v47'):
            from sim5090_diagonal_sweep import DiagonalSweepSkills
            env = DiagonalSweepSkills(args)
        elif read(args.standing_protocol).get('single_hand_nudge_v40'):
            from sim5090_single_hand_nudge import SingleHandNudgeSkills
            env = SingleHandNudgeSkills(args)
        elif read(args.standing_protocol).get('feedback_passage_v34'):
            from sim5090_ordinary_feedback import FeedbackPassageSkills
            env = FeedbackPassageSkills(args)
        else:env = OrdinarySkills(args)
    elif args.task == 'standing_probe':
        from sim5090_standing_probe import StandingProbeSkills
        env = StandingProbeSkills(args)
    elif args.task == 'rgbd_cloth':
        from sim5090_falcon_rgbd_skills import RGBDClothSkills
        env = RGBDClothSkills(args)
    elif args.task == 'cloth':
        from sim5090_falcon_cloth_skills import ClothSkills
        env = ClothSkills(args)
    else:
        env = NativeSkills(args)
    obs = env.observation()
    if (os.name=='nt' and args.ordinary_test=='workflow'
            and getattr(env,'protocol',{}).get('recovery_trace_v1')):
        # Discard unused startup pages of *this* headless camera worker once.
        # Never touch other processes, system limits or the resource checks.
        import ctypes,gc,psutil
        gc.collect()
        me=ctypes.windll.kernel32.GetCurrentProcess()
        before=psutil.virtual_memory().available/1024**2
        ok=ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(me))
        write(args.run_root/'startup_memory.json',dict(trimmed_own_working_set=bool(ok),
              before_available_mib=before,after_available_mib=psutil.virtual_memory().available/1024**2))
    peak = resources()
    updates = []
    evaluated_done = torch.zeros(args.num_envs, dtype=torch.bool, device='cuda:0')
    total_transitions = 0

    def checkpoint_save(update):
        retained=all(torch.equal(v,frozen_actor.lower_body.state_dict()[k]) for k,v in actor.lower_body.state_dict().items())
        if args.freeze_lower and not retained:
            raise RuntimeError('FROZEN_LOCOMOTION_RETENTION_FAILED')
        path = args.run_root/f'checkpoint_{update:06d}.pt'
        tmp = path.with_suffix('.tmp')
        torch.save(dict(schema='SIM5090_FALCON_SKILL_PPO_V1', actor=actor.state_dict(),
            critic=critic.state_dict(), optimizer=optimizer.state_dict(),
            critic_optimizer=critic_optimizer.state_dict(), update=update,
            frozen_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
            original_optimizer_restored=False, args=vars(args), torch_rng=torch.get_rng_state(),
            lower_actor_bitwise_matches_frozen=retained,
            stage1_checkpoint_sha256=(read(read(args.rgbd_config)['stage1_gate_report'])['checkpoint_sha256'] if args.task=='rgbd_cloth' else None),
            cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
            physics_midstate_restored=False), tmp)
        tmp.replace(path)
        write(args.run_root/'latest.json', dict(checkpoint=str(path), sha256=sha(path), update=update,
            resume_scope='Optimizer/model/RNG saved; next native episode starts from reset, not claimed mid-state restore'))

    try:
        if args.mode == 'eval':
            while not evaluated_done.all() and not STOP:
                with torch.no_grad():
                    action = actor(obs)
                    if not args.checkpoint and not args.official_upper_residual:
                        action[:, 15:] = 0
                    reward, done, bad, reasons = env.step(action)
                evaluated_done |= done
                if bad.any():
                    break  # Quarantine this native batch; never repeat a failed evaluation.
                # Quarantine failed environments; they do not become successful later.
                if done.any() and not evaluated_done.all():
                    env.reset(torch.nonzero(done).flatten())
                obs = env.observation()
                total_transitions += args.num_envs
                if env.elapsed % 400 == 0:
                    print('SKILL_EVAL', env.elapsed, 'done', int(evaluated_done.sum()), flush=True)
                    current = resources()
                    for key in ('gpu_mib', 'rss_mib'):
                        peak[key] = max(peak[key], current[key])
                if time.monotonic()-started > args.wall_limit_s:
                    raise RuntimeError('WALL_TIME_LIMIT')
        else:
            for update in range(start_update+1, start_update+args.updates+1):
                if STOP:
                    break
                buffers = [[] for _ in range(9)]
                for _ in range(args.rollout):
                    with torch.no_grad():
                        dist = actor.distribution(obs)
                        action = dist.sample()
                        if args.freeze_lower:
                            action[:, :15] = dist.mean[:, :15]
                        logs=dist.log_prob(action)
                        log_prob = torch.stack((logs[:,:15].sum(-1),logs[:,15:].sum(-1)),-1) if grouped else logs.sum(-1)
                        value = critic(obs) if grouped else critic(obs).flatten()
                        reward, done, bad, reasons = env.step(action, training=True)
                        if grouped:reward=env.actor_reward_groups.clone()
                    for buf, value_ in zip(buffers, (obs, action, log_prob, value, reward, done, teacher(obs).detach(),dist.loc,dist.scale)):
                        buf.append(value_.clone())
                    env.reset(torch.nonzero(done).flatten())
                    obs = env.observation()
                    total_transitions += args.num_envs
                ob, actions, oldlog, values, rewards, dones, teach,oldmean,oldstd = [torch.stack(b) for b in buffers]
                with torch.no_grad():
                    next_value = critic(obs) if grouped else critic(obs).flatten()
                    advantage = torch.zeros_like(rewards)
                    gae = torch.zeros_like(next_value)
                    for t in reversed(range(args.rollout)):
                        live = (~dones[t]).float()
                        if grouped:live=live[:,None]
                        delta = rewards[t] + .99*next_value*live-values[t]
                        gae = delta+.99*.95*live*gae
                        advantage[t] = gae
                        next_value = values[t]
                    returns = advantage + values
                    dims=(0,1) if grouped else None
                    advantage = (advantage-advantage.mean(dim=dims,keepdim=grouped))/(advantage.std(dim=dims,keepdim=grouped)+1.e-6)
                ob = ob.flatten(0, 1)
                actions, oldlog, teach = actions.flatten(0, 1), oldlog.flatten(0,1) if grouped else oldlog.flatten(), teach.flatten(0, 1)
                oldmean,oldstd=oldmean.flatten(0,1),oldstd.flatten(0,1)
                advantage, returns = (advantage.flatten(0,1),returns.flatten(0,1)) if grouped else (advantage.flatten(),returns.flatten())
                kl_value = 0.
                actor_step_rejected = False
                proposed_kl = 0.
                for epoch in range(4):
                    order = torch.randperm(len(ob), device='cuda:0')
                    for ids in order.chunk(4):
                        dist = actor.distribution(ob[ids])
                        logs=dist.log_prob(actions[ids])
                        log = torch.stack((logs[:,:15].sum(-1),logs[:,15:].sum(-1)),-1) if grouped else logs.sum(-1)
                        ratio = (log-oldlog[ids]).exp()
                        pg = -torch.minimum(ratio*advantage[ids], ratio.clamp(.8, 1.2)*advantage[ids]).mean()
                        # Anchor lower force-adaptive behavior; no teacher cloth truth.
                        anchor = (dist.mean[:, :15]-teach[ids, :15]).square().mean()
                        upper_anchor = (dist.mean[:, 15:]-teach[ids, 15:]).square().mean()
                        loss = pg + 2.*anchor + args.upper_anchor_coef*upper_anchor - .0001*dist.entropy().sum(-1).mean()
                        if not torch.isfinite(loss):
                            raise RuntimeError('NONFINITE_PPO_LOSS')
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
                        actor_step_rejected, proposed_kl, kl_value = bounded_actor_step(
                            actor, optimizer, ob[ids], oldmean[ids], oldstd[ids],
                            enforce=args.adaptive_actor_lr)
                        prediction=critic(ob[ids]) if grouped else critic(ob[ids]).flatten()
                        vloss = (prediction-returns[ids]).square().mean()
                        critic_optimizer.zero_grad()
                        vloss.backward()
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                        critic_optimizer.step()
                        if actor_step_rejected:
                            break
                    if actor_step_rejected or kl_value > .01:
                        break
                current = resources()
                for key in ('gpu_mib', 'rss_mib'):
                    peak[key] = max(peak[key], current[key])
                row = dict(update=update, mean_reward=float(rewards.mean()), actor_loss=float(loss),
                    critic_loss=float(vloss), kl=kl_value, teacher_mse=float(anchor),
                    upper_teacher_mse=float(upper_anchor),
                    actor_step_rejected=actor_step_rejected, proposed_kl=proposed_kl,
                    kl_estimator='Analytic diagonal-Gaussian KL(old||new) after update',
                    actor_learning_rate=float(optimizer.param_groups[0]['lr']),
                    transitions=total_transitions, failures=len(env.failures), elapsed_s=time.monotonic()-started,
                    native_physics_steps=env.elapsed, resources=current)
                updates.append(row)
                if args.adaptive_actor_lr and not actor_step_rejected and 0<kl_value<.005:
                    for group in optimizer.param_groups:
                        group['lr']=min(max(5.e-6,args.actor_learning_rate),group['lr']*1.5)
                if actor_step_rejected or kl_value > .02:
                    for group in optimizer.param_groups:
                        group['lr'] = max(1.e-7, group['lr']/1.5)
                write(args.run_root/'training_updates.json', updates)
                print('SKILL_PPO', json.dumps(row), flush=True)
                checkpoint_save(update)
                write(args.run_root/'state.json', dict(status='TRAINING', **row))
                if time.monotonic()-started > args.wall_limit_s:
                    break
                # Repeated control failures stop this curriculum, not the old research.
                if len(env.failures) >= max(8, args.num_envs*2):
                    raise RuntimeError('REPEATED_CONTROL_FAILURES')
        elapsed = time.monotonic()-started
        summary = dict(status='INTERRUPTED_AT_ROLLOUT_BOUNDARY' if STOP else
            'PARTIAL_TRAINING_WALL_LIMIT' if args.mode=='train' and len(updates)<args.updates else
            'TECHNICAL_STOP' if args.mode=='eval' and env.failures else 'COMPLETED',
            mode=args.mode, checkpoint=str(args.checkpoint) if args.checkpoint else None,
            num_envs=args.num_envs, actual_updates=len(updates), native_physics_steps=env.elapsed,
            transitions=total_transitions, wall_s=elapsed, transitions_per_s=total_transitions/elapsed,
            resource_peak=peak, failures=len(env.failures), actual_episode_results=env.episode_results,
            no_traversability_model=True, cloth_passage_validated=False)
        write(args.run_root/'summary.json', summary)
    finally:
        save_trace(env, args.run_root)


def main():
    global STOP
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('eval', 'train'), required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=6)
    p.add_argument('--height', type=float, default=.75)
    p.add_argument('--fixed-height', action='store_true')
    p.add_argument('--actuator-mode', choices=('implicit', 'explicit'), default='implicit')
    p.add_argument('--task', choices=('empty', 'cloth','foundation','foundation_contact','normal_gait','rgbd_cloth','rgbd_validate','standing_probe','ordinary_skills'), default='empty')
    p.add_argument('--normal-gait-config',type=Path)
    p.add_argument('--ordinary-test',choices=('reach','virtual_approach','dock','side','pass','locomotion','workflow'),default='reach')
    p.add_argument('--standing-test',choices=('height','reach','dock','contact'),default='height')
    p.add_argument('--standing-protocol',type=Path)
    p.add_argument('--foundation-contact',choices=('normal','heavy','rigid','empty'),default='normal')
    p.add_argument('--diagnostic-revision',choices=('legacy','v27','v31','v35','v37'),default='legacy')
    p.add_argument('--visual-validation',choices=('static','lateral'),default='static')
    p.add_argument('--foundation-bank',type=Path)
    p.add_argument('--foundation-criteria',type=Path)
    p.add_argument('--foundation-level',type=int,choices=range(6),default=0)
    p.add_argument('--force-profile-offset',type=int,default=0)
    p.add_argument('--foundation-old-reference',action='store_true')
    p.add_argument('--record-200hz',action='store_true')
    p.add_argument('--disable-periodic-stack-dump',action='store_true')
    p.add_argument('--rgbd-config',type=Path)
    p.add_argument('--side', choices=('left', 'right'), default='right')
    p.add_argument('--scene-config', type=Path)
    p.add_argument('--initial-pose',type=Path)
    p.add_argument('--visible-width-m', type=float, default=1.2)
    p.add_argument('--swept-width-m', type=float)
    p.add_argument('--candidate-margin-m', type=float, default=.05)
    p.add_argument('--cloth-stand-off-m', type=float, default=.54)
    p.add_argument('--episode-s', type=float, default=42)
    p.add_argument('--perturbation-n', type=float, default=0.)
    p.add_argument('--robot-mass-scale', type=float, default=1.)
    p.add_argument('--hand-speed-penalty', type=float, default=5.)
    p.add_argument('--normal-hand-speed-penalty',type=float,default=0.)
    p.add_argument('--arm-task',choices=('reach','mirrored_opening'),default='reach')
    p.add_argument('--velocity-tracking-weight',type=float,default=2.)
    p.add_argument('--velocity-tracking-scale',type=float,default=.02)
    p.add_argument('--upper-target-rate',type=float,default=.15,
        help='Final upper PD target slew, distinct from the unchanged real motor speed caps')
    p.add_argument('--adaptive-actor-lr',action='store_true',
        help='Bounded original-PPO-style KL adaptation, actor lr1e-7..5e-6')
    p.add_argument('--solver-position-iterations', type=int, default=8)
    p.add_argument('--solver-velocity-iterations', type=int, default=4)
    p.add_argument('--freeze-lower', action='store_true')
    p.add_argument('--upper-anchor-coef', type=float, default=.25)
    p.add_argument('--upper-tracking-weight',type=float,default=2.)
    p.add_argument('--upper-residual-bound',type=float,default=.12,
        help='Learned residual position envelope; native motor limits remain unchanged')
    p.add_argument('--upper-exploration-std',type=float)
    p.add_argument('--actor-learning-rate',type=float,default=2.e-6)
    p.add_argument('--weights-only-warmstart',action='store_true',
        help='Actor-only new curriculum; fresh critic/optimizer and zero local update counter')
    p.add_argument('--cloth-reward-version',choices=('v1','progress_v2'),default='v1')
    p.add_argument('--motion-profile',choices=('sequence','forward_hold'),default='sequence')
    p.add_argument('--official-upper-residual', action='store_true')
    p.add_argument('--goal-feedback', action='store_true')
    p.add_argument('--goal-integral-feedback',action='store_true')
    p.add_argument('--sim-velocity-scale', type=float, default=1.)
    p.add_argument('--physics-dt',type=float,choices=(.005,.0025),default=.005)
    p.add_argument('--command-speed-scale',type=float,default=1.)
    p.add_argument('--lateral-goal', type=float, default=.20)
    p.add_argument('--rollout', type=int, default=128)
    p.add_argument('--updates', type=int, default=20)
    p.add_argument('--wall-limit-s', type=float, default=1800)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--record', action='store_true')
    p.add_argument('--seed', type=int, default=5090)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--bent-seed',type=Path,help='Empty-space, stationary Native initialization only')
    args = p.parse_args()
    if args.bent_seed and not (args.task=='empty' and args.mode=='eval' and args.episode_s<12 and args.num_envs==1):
        p.error('Use a single stationary empty environment before locomotion')
    if args.num_envs < 1 or args.num_envs > 16:
        p.error('Measured-scale bound: 1..16 environments')
    if not .95 <= args.robot_mass_scale <= 1.05:
        p.error('Initial physically measured inertia variation restricted to +/-5%')
    if not .5 <= args.sim_velocity_scale <= 1.:
        p.error('Simulation motor limits can tighten within [0.5,1], never exceed original caps')
    if not .25<=args.command_speed_scale<=1.:
        p.error('This capability stage permits only reductions of the existing velocity range')
    if not .15<=args.upper_target_rate<=1.:
        p.error('Bounded free-space residual interface test permits 0.15..1.0rad/s upper target slew')
    if args.velocity_tracking_scale<=0 or args.velocity_tracking_weight<0:
        p.error('Invalid velocity tracking reward parameters')
    if not .12<=args.upper_residual_bound<=.30 or not 0<=args.upper_tracking_weight<=2:
        p.error('Invalid bounded upper adaptation envelope or reference reward')
    if args.upper_exploration_std is not None and not .005<=args.upper_exploration_std<=.08:
        p.error('Upper exploration must stay in the existing distribution bounds')
    if not 1.e-7<=args.actor_learning_rate<=2.e-5:
        p.error('Actor learning rate outside bounded skill adaptation range')
    if args.weights_only_warmstart and not args.checkpoint:
        p.error('Actor-only warm start requires an actual saved checkpoint')
    max_standoff=1.60 if args.task in ('standing_probe','ordinary_skills') else 1.20 if args.task=='rgbd_validate' or args.diagnostic_revision in ('v27','v31') else .65
    if not .35<=args.cloth_stand_off_m<=max_standoff:
        p.error('Stand-off outside the versioned task range')
    if args.task=='standing_probe':
        from sim5090_standing_preflight import validate_standing_arguments
        validate_standing_arguments(args)
    if args.task=='ordinary_skills':
        if read(args.standing_protocol).get('core_protocol')=='CORE_V1':
            from sim5090_core_probe import validate_core
            validate_core(args)
        else:
            from sim5090_ordinary_skills import validate_ordinary_arguments
            validate_ordinary_arguments(args)
    if args.task=='normal_gait':
        if args.normal_gait_config is None or not args.normal_gait_config.is_file() or args.foundation_bank is None:
            p.error('Normal gait requires the versioned curriculum and existing reference bank')
        if args.mode=='eval' and args.num_envs!=1:p.error('Guarded normal-gait evaluation uses isolated single environments')
        if read(args.normal_gait_config).get('schema')=='PROTECTED_GAIT_UPPER_PILOT_V4':
            if args.num_envs!=1 or not args.freeze_lower or not args.official_upper_residual:
                p.error('V4 requires single environment, frozen original lower actor and official upper residual')
    if args.preflight_only:
        print('PREFLIGHT_OK_NO_KIT',flush=True)
        return
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    def stop(sig, frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    lock_path = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/campaign.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        lock_exclusive(lock)
        write(args.run_root/'run_config.json', dict(**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            owner_authorization=('Rigid contact recovery engineering evaluation only; original actor, no training'
                if args.bent_seed or (args.standing_protocol and read(args.standing_protocol).get('recovery_trace_v1'))
                else '2026-11-29 project-owner instruction: FALCON virtual base/contact skill pretraining and targeted PPO'),
            code_sha256=sha(Path(__file__)), model_code_sha256=sha(Path(__file__).with_name('sim5090_falcon_skill_model.py')),
            original_falcon_source_commit='a967a6d8494f57777cf8d266a644ac8e45833301'))
        resources()
        import faulthandler
        faulthandler.enable()
        if not args.disable_periodic_stack_dump:
            faulthandler.dump_traceback_later(90, repeat=True)
        if os.name=='nt' and args.standing_protocol and read(args.standing_protocol).get('recovery_trace_v1'):
            # Worker thread only. Keep the system awake until process exit.
            # No change to display state or power plan.
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            # Request finer process-local scheduling while waiting for GPU work.
            # Physics dt and all command/observation clocks are simulation-based.
            import atexit
            if ctypes.windll.winmm.timeBeginPeriod(1)==0:
                atexit.register(ctypes.windll.winmm.timeEndPeriod,1)
        from isaaclab.app import AppLauncher
        app_started_wall=time.monotonic()
        graphics={}
        if (os.name=='nt' and args.standing_protocol and read(args.standing_protocol).get('recovery_trace_v1')
                and args.task=='ordinary_skills' and args.ordinary_test=='workflow'):
            # The Lab Windows headless-rendering experience forces Vulkan. On
            # this driver RTX SceneDB crashed before the SimulationApp returned.
            graphics['kit_args']='--/app/vulkan=false'
            print('RECOVERY_WINDOWS_GRAPHICS',graphics,flush=True)
        app = AppLauncher(**graphics,headless=True, device='cuda:0', multi_gpu=False,enable_cameras=(args.task=='ordinary_skills' and args.ordinary_test in ('dock','side','workflow')) or args.task in ('rgbd_cloth','rgbd_validate') or (args.task=='standing_probe' and args.standing_test in ('dock','contact'))).app
        if args.standing_protocol and read(args.standing_protocol).get('core_protocol_data_version','').startswith('R2M_EFFECTIVE_PROBE_V2'):
            write(args.run_root/'quality_kit_startup_timing.json',dict(app_launcher_wall_s=time.monotonic()-app_started_wall,
                scope='AppLauncher construction only; task USD build and physical initialization are separate',physics_dt_s=args.physics_dt))
        try:
            execute(args)
        except BaseException as exc:
            write(args.run_root/'failure.json', dict(status='TECHNICAL_FAILURE', reason=str(exc), traceback=traceback.format_exc()))
            raise
        finally:
            # Lab 0.48's STOP callback otherwise loops in render() during
            # headless app.close(), retaining the GPU lock after results save.
            from isaaclab.sim import SimulationContext
            SimulationContext.clear_instance()
            app.close()


if __name__ == '__main__':
    main()

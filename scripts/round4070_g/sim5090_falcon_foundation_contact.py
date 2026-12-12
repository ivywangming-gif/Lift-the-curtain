"""Stage-1 contact evaluation, before vision/opening training.

Parent supplies ``task=foundation_contact``, ``foundation_contact`` in
normal/heavy/rigid, and the ordinary Foundation/Native arguments. No CLI or Kit
launcher lives here. Required: eval, one environment, physics_dt=.005,
record_200hz=True, foundation_bank, and episode_s>=36. The existing
cloth_stand_off_m is used (0.47--0.50 m recommended for the nominal reference).

The early forward segment is a within-episode no-contact comparison, verified
afterwards from geometry. It is not a paired independent empty-scene experiment.
Repeat jobs, original/new policy comparisons, and Stage-1 aggregation belong to
the parent. capabilities_passed certifies only this contact trial's checks.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from sim5090_falcon_foundation import FoundationSkills, ArmKinematics
from sim5090_falcon_cloth_skills import ClothSkills
from sim5090_falcon_skills import NativeSkills
from run_sim5090_v1 import ROOT, read, write, sha
from lift_curtain.control.falcon_contract import (
    OFFICIAL_POLICY_JOINT_ORDER, JOINT_POS_LOWER, JOINT_POS_UPPER,
)


def contact_asset(source, kind, plane):
    """Clone a bounded ordinary curtain or matched hidden-wall scene."""
    if kind not in ('normal', 'heavy', 'rigid'):
        raise ValueError('foundation_contact must be normal, heavy, or rigid')
    asset = copy.deepcopy(source)
    spec = asset['scene_config']
    scene_id=asset.get('scene_id')
    ordinary_ids={'BI_A01_BASIC_CLOTH','BI_B_WALL_NOWALL'}
    wall_gaps={'BI_B_WALL_02CM':.02,'BI_B_WALL_04CM':.04,
               'BI_B_WALL_06CM':.06,'BI_B_WALL_08CM':.08}
    allowed=ordinary_ids|set(wall_gaps)
    if scene_id not in allowed or spec.get('scene_id')!=scene_id:
        raise ValueError('Contact accepts only the original ordinary curtain and matched hidden-wall scene IDs')
    if scene_id!='BI_A01_BASIC_CLOTH' and kind!='normal':
        raise ValueError('Matched hidden-wall mechanism trials require normal cloth physics')
    baseline=read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json')['scene_config']
    geometry=copy.deepcopy(spec.get('geometry',{}));base_geometry=copy.deepcopy(baseline['geometry'])
    geometry.pop('center_x_m',None);base_geometry.pop('center_x_m',None)
    if (geometry!=base_geometry or spec.get('physics')!=baseline['physics']
            or spec.get('topology')!=baseline['topology'] or spec.get('sheets')!=[]):
        raise ValueError('Hidden-wall trial must preserve the ordinary cloth geometry, physics and topology')
    if scene_id in ordinary_ids:
        if spec.get('wall') is not None:
            raise ValueError('No-wall control unexpectedly contains a wall')
    else:
        expected={'bottom_z_m':0.,'center_y_m':0.,'fixed':True,'height_m':2.,
                  'initial_gap_m':wall_gaps[scene_id],'thickness_m':.04,'width_m':1.2}
        if spec.get('wall')!=expected:
            raise ValueError('Hidden-wall geometry does not match its registered gap contract')
    density = float(spec['physics']['density_kg_m3'])
    if not np.isfinite(density) or not 0 < density <= 500:
        raise ValueError('Ordinary source density must be finite in (0,500] kg/m3')
    spec['geometry']['center_x_m'] = float(plane)
    spec['geometry']['center_y_m'] = 0.
    if kind == 'heavy':
        spec['physics']['density_kg_m3'] = density * 2  # bounded by 1000
    elif kind == 'rigid':
        spec['geometry']['kind'] = 'rigid_board'  # actual collider, no cloth proxy
    # A local configuration must not reuse the frozen physical configuration ID.
    import hashlib
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    asset['physical_config_id'] = spec['physical_config_id'] = digest
    return asset


def nominal_reference(bank):
    """Select nominal 40cm/.40/.37 even when V2 contains varied x/z rows."""
    for index, row in enumerate(bank['references']):
        p = np.asarray(row['expected_palm_centroid_root_m'], dtype=float)
        if (p.shape == (2, 3) and np.isfinite(p).all()
                and abs(float(row['requested_gap_m']) - .40) < 1.e-5
                and np.allclose(p[:, 0], .40, atol=.002)
                and np.allclose(p[:, 2], .37, atol=.002)
                and abs(p[0, 1] - p[1, 1] - .40) < .002):
            return index
    raise ValueError('Missing nominal 40cm gap, .40m forward, .37m vertical FK reference')


@dataclass
class ContactProgram:
    """Bounded instruction sequence. Inputs are motor feedback/odometry only."""
    phase: str = 'settle'
    entered: float = 0.
    forward_origin: float = 0.
    retract_origin: float = 0.
    response_s: float = 0.
    stop_reason: str | None = None
    transitions: list = field(default_factory=list)

    def advance(self, t, root_x, response, dt):
        duration = t - self.entered
        next_phase = None
        if self.phase == 'settle' and duration >= 12:
            next_phase = 'initial_hold'
        elif self.phase == 'initial_hold' and duration >= 2:
            self.forward_origin = root_x
            next_phase = 'no_contact_control'
        elif self.phase == 'no_contact_control' and duration >= .5:
            next_phase = 'probe'
        elif self.phase == 'probe':
            self.response_s = self.response_s + dt if response else 0.
            if self.response_s >= .10 - 1.e-9:
                self.stop_reason = 'MOTOR_ERROR_OR_EFFORT_RESPONSE'
                next_phase = 'contact_hold'
            elif root_x - self.forward_origin >= .12 or duration >= 10:
                self.stop_reason = 'PROBE_DISTANCE_OR_TIME_BOUND'
                next_phase = 'contact_hold'
        elif self.phase == 'contact_hold' and duration >= 1:
            next_phase = 'stop'
        elif self.phase == 'stop' and duration >= 1:
            self.retract_origin = root_x
            next_phase = 'retract'
        elif self.phase == 'retract' and (self.retract_origin - root_x >= .06 or duration >= 6):
            next_phase = 'post_retract'
        elif self.phase == 'post_retract' and duration >= 3:
            next_phase = 'complete'
        if next_phase:
            self.transitions.append(dict(time_s=float(t), previous=self.phase,
                                         phase=next_phase, root_x_m=float(root_x)))
            self.phase, self.entered = next_phase, t

    def speed(self, root_x, scale, forward_speed=.025):
        if self.phase in ('no_contact_control', 'probe'):
            return forward_speed * scale if root_x - self.forward_origin < .12 else 0.
        if self.phase == 'retract':
            return -.020 * scale if self.retract_origin - root_x < .06 else 0.
        return 0.


def motor_response(error_each, effort_each, control_error, control_effort):
    """Early STOP feedback, below existing physical caps; not a contact label."""
    return bool(np.any(np.asarray(error_each) - control_error > .08)
                or np.any(np.asarray(effort_each) - control_effort > .12)
                or np.any(np.asarray(effort_each) > .80))


def _finite_json(value):
    # Preserve nonfinite failure samples in NPZ, but never emit invalid JSON.
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


class FoundationContactSkills(FoundationSkills, ClothSkills):
    def build_task(self, stage):
        a = self.args
        if (a.mode != 'eval' or self.n != 1 or abs(self.dt - .005) > 1.e-10
                or not a.record_200hz or a.perturbation_n != 0
                or a.foundation_old_reference or a.episode_s < 36
                or a.arm_task != 'reach' or not .25 <= a.command_speed_scale <= 1
                or not (.35 if getattr(a,'task','') in ('standing_probe','ordinary_skills') else .47) <= a.cloth_stand_off_m <= (1.60 if getattr(a,'task','') in ('standing_probe','ordinary_skills') else 1.20 if getattr(a,'task','')=='rgbd_validate' or getattr(a,'diagnostic_revision','legacy') in ('v27','v35','v37') else .50)):
            raise ValueError('Contact requires eval, one env, raw200Hz, zero injected force, '
                             'nominal reach, >=36s, speed scale [.25,1], stand-off [.47,.50]m')
        FoundationSkills.build_task(self, stage)
        self.kind = a.foundation_contact
        self.nominal_index = nominal_reference(self.bank)
        self.program = ContactProgram()
        self.contact_rows = []
        self.contact_ready = False
        self.terminal = False
        self.cloth = self.guard = None
        self.cloth_positions, self.cloth_steps = [], []
        self.physical_error = self.failure_sample = None
        self.privileged_geometry_events = []
        self.hand_speed_diagnostic_events = []
        self.cloth_speed_diagnostic_events = []
        self.cloth_guard_component_rows = []
        self.cloth_initial_window = []
        self.pass_records = []  # Cloth save only; no passage computation is run.
        self.board_contacts = []
        self.audit_nodes = None
        self.audit_cloth_speed = 0.
        self.settled_nodes = None
        self.plane = .72
        self.side_y = 0.
        if self.kind=='empty':
            write(a.run_root/'effective_scene.json',dict(stage=1,foundation_contact='empty',
                actual_obstacle_present=False,virtual_audit_plane=self.plane,stand_off_m=a.cloth_stand_off_m,
                comparison='True empty-scene paired control; same robot, commands, guards, state and physical parameters'))
            return
        source = a.scene_config or ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json'
        if getattr(self,'protocol',{}).get('core_authored_plane_revision')=='EXPA_AUTHORED_PLANE_FIXED_ROBOT_V1':
            # Opt-in physical placement for new registered Train controls.
            # Old protocols retain their exact 0.72m placement. Robot root is
            # kept at the common initialization by the registered stand-off.
            self.plane=float(read(source)['scene_config']['geometry']['center_x_m'])
            if not np.isfinite(self.plane)or not .72<=self.plane<=1.50:
                raise ValueError('EXPA_AUTHORED_PLANE_OUTSIDE_REGISTERED_CONTROL_RANGE')
        if getattr(self,'protocol',{}).get('recovery_wall_front_m') is not None:
            # Keep the 0.72 m construction frame and the exact same root reset.
            # A separate board offset is authored in the scene, never in commands.
            spec=read(source)['scene_config']
            expected=float(self.protocol['recovery_wall_front_m'])
            if abs(self.plane + spec['wall']['initial_gap_m'] - expected)>1e-7:
                raise ValueError('RECOVERY_MISMATCHED_BARRIER')
        if getattr(a,'task','') in ('standing_probe','ordinary_skills') and read(source)['scene_id'] in ('BI_C_LEFT_EDGE_FIXED','BI_C_RIGHT_EDGE_FIXED'):
            self.asset=copy.deepcopy(read(source));spec=self.asset['scene_config'];spec['geometry']['center_x_m']=self.plane;spec['geometry']['center_y_m']=0.
            import hashlib
            self.asset['physical_config_id']=spec['physical_config_id']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
        elif getattr(a,'task','')=='ordinary_skills' and (read(source)['scene_config'].get('core_protocol_asset') or read(source)['scene_config'].get('diagnostic_short_curtain') or read(source)['scene_config'].get('diagnostic_width_nudge_v40')):
            self.asset=copy.deepcopy(read(source));self.asset['scene_config']['geometry']['center_x_m']=self.plane
        else:self.asset = contact_asset(read(source), self.kind, self.plane)
        from bimanual_dynamic_scene_builder import BimanualSceneComposer
        from physics_scene_builder import serialize_bundle
        from pxr import UsdGeom
        UsdGeom.Xform.Define(stage, '/World/Bimanual')
        result = BimanualSceneComposer().build_native(stage, self.asset, prim_root='/World/Bimanual')
        self.bundle = result['fabric_bundle']
        self.binding = serialize_bundle(self.bundle, door=result['door'], prim_root='/World/Bimanual')
        stage.GetPrimAtPath('/World/Bimanual').SetCustomDataByKey(
            'round4070BundleMetadataJson', json.dumps(self.binding))
        write(a.run_root/'effective_scene.json', dict(asset=self.asset, source_sha256=sha(source),
              foundation_contact=self.kind, density_multiplier=2 if self.kind == 'heavy' else 1,
              stand_off_m=a.cloth_stand_off_m, stage=1, geometry_in_controller=False))

    def reset(self, ids):
        if not len(ids) or getattr(self, 'terminal', False):
            return  # Parent eval calls reset(done); never recycle this contact trial.
        if getattr(self, 'contact_ready', False):
            raise RuntimeError('Foundation contact needs an independent process for each repeat')
        # ClothSkills.reset's super resolves to NativeSkills in this explicit MRO.
        ClothSkills.reset(self, ids)
        root = self.robot.data.root_state_w[ids].clone()
        root[:, 0] = self.plane - self.args.cloth_stand_off_m
        root[:, 1] = 0.
        self.robot.write_root_state_to_sim(root, env_ids=ids)

    def _fk(self, upper):
        result = []
        for h, side in enumerate(('left', 'right')):
            names = OFFICIAL_POLICY_JOINT_ORDER[15 + 7*h:22 + 7*h]
            pose = self.kinematics.pose(side + '_rubber_hand', dict(zip(names, upper[7*h:7*h+7])))
            result.append(pose[:3, 3] + pose[:3, :3] @ self.bank['palm_offsets'][h])
        return np.asarray(result)

    def initialize_task(self, stage):
        # Foundation owns raw buffers, offsets and reward bookkeeping; do not
        # delegate initialization to the Stage-2 near-candidate reset path.
        FoundationSkills.initialize_task(self, stage)
        self.bank_indices[:] = self.nominal_index
        self.hold_reference = self.reference_bank[self.nominal_index].clone()
        if sha(self.bank['urdf']) != self.bank['urdf_sha256']:
            raise ValueError('Reference URDF hash changed')
        self.kinematics = ArmKinematics(self.bank['urdf'])
        nominal = self.hold_reference.cpu().numpy()
        analytic = self._fk(nominal)
        if not np.allclose(analytic, self.bank['references'][self.nominal_index]['expected_palm_centroid_root_m'], atol=.001):
            raise ValueError('Nominal reference differs from analytic palm-centroid FK')
        if np.any(nominal < JOINT_POS_LOWER[15:]) or np.any(nominal > JOINT_POS_UPPER[15:]):
            raise ValueError('Nominal reference is outside original motor positions')
        self.reference_local[:] = self.torch.tensor(analytic, device=self.device)
        self.stabilized_reference_world=None
        self.stabilization_rows=[]
        self.smoothed_walk=self.torch.zeros(self.n,device=self.device)
        self.force_current = self.torch.zeros((1, 2, 3), device=self.device)
        from audit_sim5090_cloth import bind_library, prepared_parts
        library_path = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
        if sha(library_path) != self.bank['native_library_sha256']:
            raise ValueError('Reference palm offsets and native collision library differ')
        self.library = bind_library(self.args.run_root, library_path)
        self.parts = [dict(p, geometry=g) for p, g in prepared_parts(self.library)]
        if self.kind not in ('rigid','empty'):
            import omni.kit.app
            omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
                'isaacsim.core.experimental.prims', True)
            self.cloth = self.bundle.make_deformable()
            from physics_scene_builder import array
            self.rest = array(self.cloth.get_nodal_positions()[0])[0].copy()
            self.rest_velocity = array(self.cloth.get_nodal_velocities())[0].copy()
            stage.GetRootLayer().Export(str(self.args.run_root/'g1_safety_scene.usd'))
            from sim5090_v4_cloth_guard import NativeClothGuard
            self.guard = NativeClothGuard(self.args.run_root, self.bundle)
        if self.kind=='rigid' or getattr(self,'asset',{}).get('scene_id','').startswith('BI_B_WALL_'):
            # NativeSkills' callback still enforces the unchanged 5mm limit.
            # The same listener records real hand/wall contacts in E5; it is
            # diagnostic evidence only and never steers the probe.
            from omni.physx import get_physx_simulation_interface
            from pxr import PhysicsSchemaTools
            def board_contact(headers, data):
                for header in headers:
                    actors = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (header.actor0, header.actor1)]
                    if not any('/World/Bimanual/RigidBarrier' in p for p in actors):
                        continue
                    if getattr(self,"protocol",{}).get('recovery_trace_v1'):
                        for j in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                            point = data[j]
                            self.board_contacts.append(dict(step=self.elapsed+1,actors=actors,
                                separation_m=float(point.separation),
                                impulse=np.asarray(point.impulse).tolist() if hasattr(point,'impulse') else None))
                        continue
                    if not any(s + '_rubber_hand' in p for p in actors for s in ('left', 'right')):
                        continue
                    for j in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                        self.board_contacts.append(dict(step=self.elapsed + 1, actors=actors,
                                                        separation_m=float(data[j].separation)))
            self.board_subscription = get_physx_simulation_interface().subscribe_contact_report_events(board_contact)
        candidate = nominal.copy()
        candidate[[0, 7]] += .18
        candidate_legal = bool(np.all(candidate >= JOINT_POS_LOWER[15:])
                               and np.all(candidate <= JOINT_POS_UPPER[15:]))
        criteria = self.args.foundation_criteria or Path(self.args.foundation_bank).with_name('foundation_acceptance_v1.json')
        self.limits = read(criteria)['limits']
        write(self.args.run_root/'foundation_contact_contract.json', dict(
            stage=1, mode='eval', foundation_contact=self.kind, reference_bank_sha256=sha(self.args.foundation_bank),
            criteria_sha256=sha(criteria), nominal_bank_index=self.nominal_index,
            nominal_palm_centroid_root_m=analytic.tolist(), reference_gap_m=.40,
            optional_plus_shoulder_pitch_rad=.18, optional_pitch_legal=candidate_legal,
            optional_pitch_palm_root_m=self._fk(candidate).tolist() if candidate_legal else None,
            arm_retract_applied=False, retract='Body odometry target 0.06m back, <=0.020m/s, <=6s; same arm reference',
            forward=('<=0.080m/s, <=0.12m odometry advance, <=10s probe' if getattr(self.args,'diagnostic_revision','legacy') in ('v35','v37') else '<=0.025m/s, <=0.12m odometry advance, <=10s probe'),
            diagnostic_revision=getattr(self.args,'diagnostic_revision','legacy'),
            motor_feedback=dict(error_increase_rad=.08, effort_ratio_increase=.12, effort_ratio_early_stop=.80, sustained_s=.10),
            comparison='Early identical-reference forward segment, audit-verified no contact; not an independent paired control',
            physics_hz=200, policy_hz=50, geometry_is='Audit and unchanged safety only',
            native_safety='Unchanged NativeSkills.step and NativeClothGuard; near hand .20 X/.50 norm m/s',
            independent_repeat_jobs_required=True))
        self.contact_ready = True

    def commands(self):
        torch = self.torch
        if not getattr(self, 'contact_ready', False):
            self.command = torch.zeros((self.n, 3), device=self.device)
            self.goal_y = torch.zeros(self.n, device=self.device)
            self.walk = torch.zeros(self.n, device=self.device)
            return self.command
        desired=self.hold_reference[None]
        if getattr(self.args,'diagnostic_revision','legacy')=='v27' and self.elapsed*self.dt>=12:
            desired=self.stabilized_arm_reference()
        self.upper += (desired - self.upper).clamp(-.008 if getattr(self.args,'diagnostic_revision','legacy')=='v27' else -.003,
                                                     .008 if getattr(self.args,'diagnostic_revision','legacy')=='v27' else .003)
        # FK of the actual slewed joint reference, not interpolation of FK endpoints.
        self.reference_local[:] = torch.tensor(self._fk(self.upper[0].cpu().numpy()), device=self.device)
        d = self.robot.data
        q = d.root_quat_w
        yaw = torch.atan2(2*(q[:, 0]*q[:, 3] + q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2 + q[:, 3]**2))
        # V35 tests the already-used original 0.08m/s forward command with
        # clear initialization. The near-field actual-speed guard is unchanged.
        speed = self.program.speed(float(d.root_pos_w[0, 0]), self.args.command_speed_scale,
                                   .080 if getattr(self.args,'diagnostic_revision','legacy') in ('v35','v37') else .025)
        vel = torch.zeros_like(self.last_command)
        vel[:, 0], vel[:, 1] = torch.cos(yaw)*speed, -torch.sin(yaw)*speed
        vel[:, 2] = torch.where((yaw.abs() > .05) & (abs(speed) > .001), (-yaw*.5).clamp(-.10, .10), 0.)
        self.command = self.last_command + (vel - self.last_command).clamp(-.002, .002)
        self.last_command = self.command.clone()
        self.goal_y = torch.zeros(self.n, device=self.device)
        self.walk = (self.command.norm(dim=-1) > .001).float()
        if getattr(self.args,'diagnostic_revision','legacy')=='v37':
            # The original policy explicitly supports zero-velocity tapping.
            # Keep that binary trained mode through STOP/retract; return to
            # standing for the last post-retract second. No arm withdrawal or
            # extra body command is added and all actual-speed caps still apply.
            tapping=self.program.phase in ('no_contact_control','probe','contact_hold','stop','retract')
            tapping=tapping or (self.program.phase=='post_retract' and self.elapsed*self.dt-self.program.entered<2.)
            if tapping:self.walk[:]=1.
        if getattr(self.args,'diagnostic_revision','legacy')=='v31':
            # Preserve the requested .025/.020 m/s commands and native guards.
            # Only remove the instantaneous0->1/1->0 learned gait-mode jump.
            self.smoothed_walk+=(self.walk-self.smoothed_walk).clamp(-.02,.02)
            self.walk=self.smoothed_walk.clone()
        return self.command

    def stabilized_arm_reference(self):
        """Task-space base-motion compensation using measured proprioception.

        A slow world target follows the executed body command; measured root
        motion is counteracted through bounded original arm references. No
        scene geometry/force truth, policy weights or motor limits are changed.
        Native world pose here is Stage1 diagnostic odometry, explicitly not a
        deployable visual result. RGBD validation uses its own legal odometry.
        """
        from scipy.spatial.transform import Rotation
        from scipy.optimize import least_squares
        d=self.robot.data;root=d.root_state_w[0].cpu().numpy()
        rot=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
        palm=self.centroids()[0][0].cpu().numpy()
        if self.stabilized_reference_world is None:self.stabilized_reference_world=palm.copy()
        speed=self.program.speed(float(root[0]),self.args.command_speed_scale)
        self.stabilized_reference_world[:,0]+=speed*.02
        # Do not allow a growing unreachable world target to pull the arms.
        delta=self.stabilized_reference_world-palm
        self.stabilized_reference_world=palm+np.clip(delta,-.04,.04)
        local=(self.stabilized_reference_world-root[None,:3])@rot
        current=self.upper[0].cpu().numpy();answer=current.copy()
        for h,side in enumerate(('left','right')):
            names=OFFICIAL_POLICY_JOINT_ORDER[15+7*h:22+7*h]
            def point(q):
                t=self.kinematics.pose(side+'_rubber_hand',dict(zip(names,q)))
                return t[:3,3]+t[:3,:3]@self.bank['palm_offsets'][h]
            original=current[7*h:7*h+7]
            low=np.maximum(JOINT_POS_LOWER[15+7*h:22+7*h]+.03,original-.008)
            high=np.minimum(JOINT_POS_UPPER[15+7*h:22+7*h]-.03,original+.008)
            fit=least_squares(lambda q:np.r_[10*(point(q)-local[h]),.05*(q-original)],
                np.clip(original,low+1.e-8,high-1.e-8),bounds=(low,high),max_nfev=12)
            answer[7*h:7*h+7]=fit.x
        if self.elapsed%20==0:self.stabilization_rows.append(dict(step=self.elapsed,
            target_world_m=self.stabilized_reference_world.tolist(),actual_palm_world_m=palm.tolist(),
            bounded_reference_change_rad=(answer-current).tolist(),phase=self.program.phase))
        return self.torch.tensor(answer[None],device=self.device,dtype=self.upper.dtype)

    def external_forces(self):
        self.force_current = self.torch.zeros((1, 2, 3), device=self.device)
        return self.force_current, True  # Contact is physical, never a scripted wrench.

    def task_reward(self):
        self.last_upper_reward = self.torch.zeros(1, device=self.device)
        return self.last_upper_reward  # No opening/through/progress reward, eval only.

    def _record_privileged_geometry_failure(self, failure):
        """Record geometry-only evidence without changing deployment control."""
        event = dict(completed_physics_step=self.elapsed + 1,
                     status=failure['status'], details=failure,
                     control_effect='DIAGNOSTIC_ONLY' if self.protocol.get('deployment_consistent_online_v1') else 'LEGACY_HARD_STOP')
        self.privileged_geometry_events.append(event)
        if not self.protocol.get('deployment_consistent_online_v1'):
            self.physical_error = failure['status']
        return event

    def _record_hand_speed_gate(self, points, velocities, source):
        points = np.asarray(points, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        distance = np.abs(points[..., 0] - self.plane)
        if distance.ndim > 1:
            distance = distance.min(axis=-1)
        event = dict(
            completed_physics_step=self.elapsed + 1,
            time_s=(self.elapsed + 1) * self.dt,
            phase=getattr(self, 'phase', None), source=source,
            nearfield_reference_plane_x_m=float(self.plane),
            nearfield_distance_each_m=distance.tolist(),
            max_abs_world_x_speed_mps=float(np.max(np.abs(velocities[..., 0]))),
            max_surface_speed_mps=float(np.max(np.linalg.norm(velocities, axis=-1))),
            legacy_thresholds=dict(world_x_mps=.20, surface_norm_mps=.50),
            policy=self.protocol.get('hand_speed_policy', 'absolute_world_v1'),
            deployment_diagnostic_only=bool(self.protocol.get('deployment_consistent_online_v1')),
        )
        self.hand_speed_diagnostic_events.append(event)
        return event

    def persist_contact_diagnostics(self):
        if self.cloth_guard_component_rows:
            write(self.args.run_root/'cloth_guard_components.json', _finite_json(dict(
                schema='SIM5090_CLOTH_GUARD_COMPONENTS_V1',
                thresholds=dict(node_speed_mps=5., neighbor_stretch=3., attachment_drift_m=.02),
                control_effect='HARD_STOP_NONFINITE_ATTACHMENT_OR_STRETCH; NODE_SPEED_DIAGNOSTIC_ONLY_DEPLOYMENT_CONSISTENT',
                node_speed_diagnostic_events=self.cloth_speed_diagnostic_events,
                rows=self.cloth_guard_component_rows,
                raw_mesh_window_path='cloth_initial_window.npz')))
        if self.cloth_initial_window:
            np.savez_compressed(self.args.run_root/'cloth_initial_window.npz',
                step=np.asarray([x[0] for x in self.cloth_initial_window], dtype=np.int64),
                positions=np.stack([x[1] for x in self.cloth_initial_window]),
                velocities=np.stack([x[2] for x in self.cloth_initial_window]),
                rest=np.asarray(self.rest), edges=np.asarray(self.bundle.edges))
        if self.hand_speed_diagnostic_events:
            write(self.args.run_root/'hand_speed_diagnostic_events.json', _finite_json(dict(
                schema='SIM5090_HAND_SPEED_GATE_DIAGNOSTIC_V1',
                control_effect='DIAGNOSTIC_ONLY' if self.protocol.get('deployment_consistent_online_v1') else 'LEGACY_HARD_STOP',
                events=self.hand_speed_diagnostic_events)))
        if self.cloth_speed_diagnostic_events:
            write(self.args.run_root/'cloth_speed_diagnostic_events.json', _finite_json(dict(
                schema='SIM5090_CLOTH_NODE_SPEED_DIAGNOSTIC_V1',
                threshold_mps=5., control_effect='DIAGNOSTIC_ONLY',
                events=self.cloth_speed_diagnostic_events)))

    def task_safety(self):
        """ClothSkills' native guards, excluding its passage geometry/reward."""
        if not self.contact_ready:
            return None
        if self.cloth is not None:
            from physics_scene_builder import array
            nodes = array(self.cloth.get_nodal_positions()[0])[0].copy()
            velocity = array(self.cloth.get_nodal_velocities())[0].copy()
            self.audit_nodes = nodes
            self.audit_cloth_speed = float(np.linalg.norm(velocity, axis=1).max())
            if not np.isfinite(nodes).all() or not np.isfinite(velocity).all():
                self.physical_error = 'NONFINITE_CLOTH'
            else:
                drift = self.bundle.constraint_drifts(nodes, self.rest)
                stretch = self.bundle.max_neighbor_stretch(nodes, self.rest)
                node_speed = float(np.linalg.norm(velocity, axis=1).max())
                edges = self.bundle.edges
                edge_ratio = (np.linalg.norm(nodes[edges[:, 0]] - nodes[edges[:, 1]], axis=1)
                              / np.maximum(np.linalg.norm(self.rest[edges[:, 0]] - self.rest[edges[:, 1]], axis=1), 1.e-9)) if len(edges) else np.ones(1)
                self.cloth_guard_component_rows.append(dict(
                    step=self.elapsed + 1, time_s=(self.elapsed + 1) * self.dt,
                    phase=getattr(self, 'phase', None), max_node_speed_mps=node_speed,
                    attachment_drift_m=np.asarray(drift, dtype=float).tolist(),
                    max_neighbor_stretch=float(stretch), max_edge_ratio=float(np.max(edge_ratio)),
                    speed_over_5mps=bool(node_speed > 5.),
                    attachment_over_20mm=bool(max(drift) > .02),
                    stretch_over_3=bool(stretch > 3.)))
                if len(self.cloth_initial_window) < 41:
                    self.cloth_initial_window.append((self.elapsed + 1, nodes.copy(), velocity.copy()))
                if self.protocol.get('single_hand_nudge_v40') if hasattr(self,'protocol') else False:
                    from sim5090_cloth_step_diagnostics import record_cloth_guard
                    record_cloth_guard(self,nodes,velocity,drift,stretch)
                if getattr(self,'protocol',{}).get('deployment_consistent_online_v1'):
                    if node_speed > 5.:
                        self.cloth_speed_diagnostic_events.append(dict(
                            completed_physics_step=self.elapsed + 1,
                            time_s=(self.elapsed + 1) * self.dt,
                            phase=getattr(self, 'phase', None),
                            max_node_speed_mps=node_speed,
                            attachment_drift_m=np.asarray(drift, dtype=float).tolist(),
                            max_neighbor_stretch=float(stretch),
                            control_effect='DIAGNOSTIC_ONLY'))
                    if max(drift)>.02:self.physical_error='CLOTH_ATTACHMENT_DRIFT'
                    elif stretch>3:self.physical_error='CLOTH_NEIGHBOR_STRETCH'
                elif getattr(self,'protocol',{}).get('core_gate_revision')=='CORE_EVIDENCE_GATES_V2':
                    # Do not confuse a project node-speed alert with native
                    # solver validity. Structural/attachment/penetration and
                    # all robot guards remain hard stops; old protocols retain
                    # the exact original composite guard below.
                    if max(drift)>.02:self.physical_error='CLOTH_ATTACHMENT_DRIFT'
                    elif stretch>3:self.physical_error='CLOTH_NEIGHBOR_STRETCH'
                elif max(drift) > .02 or stretch > 3 or np.linalg.norm(velocity, axis=1).max() > 5:
                    self.physical_error = 'CLOTH_ATTACHMENT_STRETCH_OR_SPEED'
                failure = self.guard.check(self.elapsed + 1, nodes,
                    self.robot.data.body_link_pos_w[0].cpu().numpy(),
                    self.robot.data.body_link_quat_w[0].cpu().numpy())
                if failure:
                    self._record_privileged_geometry_failure(failure)
            if (self.elapsed + 1) % self.record_stride == 0:
                self.cloth_positions.append(nodes)
                self.cloth_steps.append(self.elapsed + 1)
        hands = self.robot.data.body_link_pos_w[0, self.hands].cpu().numpy()
        speed = self.robot.data.body_link_lin_vel_w[0, self.hands].cpu().numpy()
        if np.any(np.abs(hands[:, 0] - self.plane) < .15):
            if not np.isfinite(hands).all() or not np.isfinite(speed).all():
                self.physical_error = 'NONFINITE_HAND_SURFACE_STATE'
            else:
                from sim5090_ordinary_speed_policy import hand_speed_violation
                if hand_speed_violation(self,hands,speed):
                    self._record_hand_speed_gate(hands, speed, 'FOUNDATION_CONTACT_HAND_LINK')
                    if not self.protocol.get('deployment_consistent_online_v1'):
                        self.physical_error = 'HAND_NEARFIELD_SPEED_LIMIT'
        if self.physical_error and self.failure_sample is None:
            self.failure_sample = dict(completed_physics_step=self.elapsed + 1, reason=self.physical_error,
                plane_x_m=self.plane, hand_world_m=hands.tolist(), hand_velocity_mps=speed.tolist(),
                root_state=self.robot.data.root_state_w[0].cpu().tolist(),
                q=self.robot.data.joint_pos[0].cpu().tolist(), qdot=self.robot.data.joint_vel[0].cpu().tolist(),
                q_cmd=self.target[0, self.to_isaac].cpu().tolist())
        return self.physical_error

    def _geometry_audit(self, palm):
        # Never read by commands(), motor_response(), or ContactProgram.
        from audit_sim5090_cloth import world_aabb
        from collision_clearance import _rotations
        poses = self.robot.data.body_link_pos_w[0].cpu().numpy()
        rotations, _ = _rotations(self.robot.data.body_link_quat_w[0].cpu().numpy(), 1.e-4)
        max_x = max(world_aabb(p['geometry']['aabb'], rotations[p['body_index']], poses[p['body_index']])[1][0]
                    for p in self.parts)
        if self.cloth is None:
            front = self.plane if self.kind=='empty' else self.bundle.evaluation_metadata['wall']['center_xyz'][0] - self.bundle.evaluation_metadata['wall']['size_xyz'][0]/2
            return dict(audit_separation_m=float(front - max_x), cloth_dx_m=0.,
                        cloth_speed_max_mps=0., palm_node_distance_m=0.)
        nodes = self.audit_nodes
        if nodes is None or not np.isfinite(nodes).all():
            return dict(audit_separation_m=float('nan'), cloth_dx_m=float('nan'),
                        cloth_speed_max_mps=float('nan'), palm_node_distance_m=float('nan'))
        if self.settled_nodes is None and self.program.phase == 'initial_hold':
            self.settled_nodes = nodes.copy()
        baseline = self.rest if self.settled_nodes is None else self.settled_nodes
        return dict(audit_separation_m=float(nodes[:, 0].min() - max_x),
                    cloth_dx_m=float(np.max(np.abs(nodes[:, 0] - baseline[:, 0]))),
                    cloth_speed_max_mps=self.audit_cloth_speed,
                    palm_node_distance_m=float(np.linalg.norm(nodes[None] - palm[:, None], axis=-1).min()))

    def record_physics_sample(self):
        FoundationSkills.record_physics_sample(self)
        if not self.contact_ready:
            return
        d = self.robot.data
        palm, velocity = self.centroids()
        palm, velocity = palm[0].cpu().numpy(), velocity[0].cpu().numpy()
        root = d.root_state_w[0].cpu().numpy()
        q = root[3:7]
        yaw = np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1-2*(q[2]**2 + q[3]**2))
        local = palm - root[None, :3]
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.stack((c*local[:, 0]+s*local[:, 1], -s*local[:, 0]+c*local[:, 1], local[:, 2]), -1)
        qoff = d.joint_pos[0, self.to_official].cpu().numpy()
        error = (self.target[0].cpu().numpy() - qoff)[15:].reshape(2, 7)
        effort = (d.applied_torque[0, self.to_official].abs()/self.elim).cpu().numpy()[15:].reshape(2, 7)
        error_each = np.sqrt(np.mean(error**2, axis=1))
        effort_each = effort.max(axis=1)
        row = dict(step=int(self.elapsed), time_s=self.elapsed*self.dt, phase=self.program.phase,
                   root=root.copy(), palm=palm, palm_velocity=velocity, local_palm=local,
                   tracking_error_m=float(np.sqrt(np.mean(np.sum((local-self.reference_local[0].cpu().numpy())**2, axis=-1)))),
                   gap_m=float(local[0, 1]-local[1, 1]), error_each=error_each, effort_each=effort_each,
                   command=self.command[0].cpu().numpy().copy(),
                   tilt=float(d.projected_gravity_b[0, :2].norm()),
                   knees=qoff[[3, 9]], height_error_m=float(root[2]-self.heights[0].item()),
                   **self._geometry_audit(palm))
        self.contact_rows.append(row)
        # Calibration uses only legal motor feedback from the early control.
        # Geometry validates the comparison later; it cannot change the action.
        if row['phase'] == 'no_contact_control':
            controls = [r for r in self.contact_rows if r['phase'] == 'no_contact_control']
            self.control_error = np.mean([r['error_each'] for r in controls], axis=0)
            self.control_effort = np.mean([r['effort_each'] for r in controls], axis=0)
        response = (hasattr(self, 'control_error')
                    and motor_response(error_each, effort_each, self.control_error, self.control_effort))
        self.program.advance(row['time_s'], float(root[0]), response, self.dt)

    def step(self, action, training=False):
        if training:
            raise ValueError('Foundation contact is Stage-1 evaluation only')
        reward, done, bad, reasons = FoundationSkills.step(self, action, training=False)
        if self.program.phase == 'complete' and not bool(done[0]):
            done[:] = True
            self.episode_results.append(dict(env=0, policy_steps=int(self.age[0]),
                time_s=self.elapsed*self.dt, technical_failure=None, completed_motion_program=True,
                interpretation='Bounded contact program completed; see foundation_contact_result checks'))
        self.terminal = bool(done[0])
        return reward, done, bad, reasons

    def save_task(self):
        FoundationSkills.flush_raw(self)
        if self.cloth is not None:
            ClothSkills.save_task(self)  # Retain actual cloth states, guard and failure sample.
        self.persist_contact_diagnostics()
        if self.contact_rows:
            np.savez_compressed(self.args.run_root/'foundation_contact_trace.npz',
                **{key: np.asarray([r[key] for r in self.contact_rows]) for key in self.contact_rows[0]})
        result = summarize_contact(self.contact_rows, self.program, self.kind, self.limits,
                                   bool(self.failures or self.physical_error or self.contact_violations), self.board_contacts)
        result.update(foundation_contact=self.kind, seed=self.args.seed,
            checkpoint=str(self.args.checkpoint) if self.args.checkpoint else None,
            physics_steps=self.elapsed, raw_index=str(self.record_dir/'index.json'),
            physical_error=self.physical_error, failure_sample=self.failure_sample,
            native_failures=self.failures, board_contact_records=self.board_contacts,
            guard=self.guard.report() if self.guard else None,
            privileged_geometry_diagnostic_events=self.privileged_geometry_events,
            privileged_geometry_control_disabled=bool(self.protocol.get('deployment_consistent_online_v1')),
            deployment_consistency_revision=self.protocol.get('core_protocol_data_version'),
            minimum_native_ground_support_m=self.minimum_native_ground_support,
            native_contact_violations=self.contact_violations,
            independent_repeat_jobs_required=True, stage1_passed=False,
            comparison_limit='Within-run early no-contact segment; independent paired control and repeated seeds still required',
            no_traversability_model=True, geometry_in_action_decisions=False)
        write(self.args.run_root/'foundation_contact_result.json', _finite_json(result))
        if self.stabilization_rows:write(self.args.run_root/'bounded_base_arm_compensation.json',dict(
            revision='v27',reference_rate_max_rad_s=.4,motor_limits_unchanged=True,
            odometry='Native root state used only in this diagnostic; not claimed deployed RGBD odometry',rows=self.stabilization_rows))


def summarize_contact(rows, program, kind, limits, unsafe, board_contacts):
    """Strict local evidence gate; missing/truncated/unsafe trials fail closed."""
    phases = {}
    for phase in ('initial_hold', 'no_contact_control', 'probe', 'contact_hold', 'stop', 'retract', 'post_retract'):
        selected = [r for r in rows if r['phase'] == phase]
        if not selected:
            phases[phase] = dict(samples=0)
            continue
        root = np.asarray([r['root'] for r in selected])
        palms = np.asarray([r['palm'] for r in selected])
        phases[phase] = dict(samples=len(selected), duration_s=len(selected)*.005,
            root_displacement_m=(root[-1, :3]-root[0, :3]).tolist(),
            palm_displacement_each_m=(palms[-1]-palms[0]).tolist(),
            root_speed_rms_mps=float(np.sqrt(np.mean(root[:, 7:10]**2))),
            drift_xy_m=float(np.linalg.norm(root[-1, :2]-root[0, :2])),
            pelvis_p10_m=float(np.quantile(root[:, 2], .1)),
            height_rmse_m=float(np.sqrt(np.mean([r['height_error_m']**2 for r in selected]))),
            knee_p95_rad=float(np.quantile([r['knees'] for r in selected], .95)),
            tilt_rms=float(np.sqrt(np.mean([r['tilt']**2 for r in selected]))),
            palm_gap_rmse_m=float(np.sqrt(np.mean([(r['gap_m']-.40)**2 for r in selected]))),
            palm_tracking_rmse_m=float(np.sqrt(np.mean([r['tracking_error_m']**2 for r in selected]))),
            hand_forward_p10_each_m=np.quantile([r['local_palm'][:, 0] for r in selected], .1, axis=0).tolist(),
            motor_error_each_rad=np.mean([r['error_each'] for r in selected], axis=0).tolist(),
            effort_ratio_each=np.mean([r['effort_each'] for r in selected], axis=0).tolist(),
            max_command_mps=float(np.max(np.abs([r['command'][:2] for r in selected]))),
            minimum_audit_separation_m=float(min(r['audit_separation_m'] for r in selected)),
            cloth_speed_peak_mps=float(max(r['cloth_speed_max_mps'] for r in selected)),
            cloth_dx_peak_m=float(max(r['cloth_dx_m'] for r in selected)))
    control = phases['no_contact_control']
    contact = phases['contact_hold']
    comparison = None
    if control['samples'] and contact['samples']:
        comparison = dict(
            motor_error_change_each_rad=(np.asarray(contact['motor_error_each_rad'])-control['motor_error_each_rad']).tolist(),
            effort_ratio_change_each=(np.asarray(contact['effort_ratio_each'])-control['effort_ratio_each']).tolist())
    control_valid = bool(control['samples'] >= 80 and control['minimum_audit_separation_m'] > .005
                         and not any(r['step'] <= max((x['step'] for x in rows if x['phase'] == 'no_contact_control'), default=0)
                                     for r in board_contacts))
    motor_changed = bool(comparison and (max(comparison['motor_error_change_each_rad']) > .02
                                        or max(comparison['effort_ratio_change_each']) > .03))
    interaction = [r for r in rows if r['phase'] in ('probe', 'contact_hold')]
    probe_start = min((r['step'] for r in interaction), default=10**12)
    probe_end = max((r['step'] for r in interaction), default=-1)
    if kind == 'rigid':
        physical_contact = any(probe_start <= r['step'] <= probe_end for r in board_contacts)
        obstruction = bool(physical_contact and contact['samples'] and abs(contact['root_displacement_m'][0]) <= .02)
        response = dict(native_hand_board_contact=physical_contact, rigid_hold_obstruction=obstruction)
    else:
        deformation = max((r['cloth_dx_m'] for r in interaction), default=0.)
        control_deformation = control.get('cloth_dx_peak_m', 0.)
        near = min((r['palm_node_distance_m'] for r in interaction), default=float('inf'))
        physical_contact = bool(deformation > control_deformation + .01 and near < .08)
        obstruction = True
        response = dict(cloth_dx_peak_m=deformation, control_cloth_dx_peak_m=control_deformation,
                        nearest_palm_node_m=near, deformation_and_proximity=physical_contact,
                        interpretation='Deformation/proximity plus motor response required; geometry alone is insufficient')
    def stable(phase):
        p = phases[phase]
        return bool(p['samples'] >= 100 and p['pelvis_p10_m'] >= limits['pelvis_p10_min_m']
                    and p['height_rmse_m'] <= limits['height_rmse_max_m']
                    and p['knee_p95_rad'] <= limits['knee_p95_max_rad']
                    and p['tilt_rms'] <= .12
                    and p['palm_gap_rmse_m'] <= limits['gap_rmse_max_m']
                    and p['palm_tracking_rmse_m'] <= limits['hand_position_rmse_max_m']
                    and min(p['hand_forward_p10_each_m']) >= limits['hand_forward_p10_min_m'])
    stop = phases['stop']
    retract = phases['retract']
    recovery_tail = [r for r in rows if r['phase'] == 'post_retract'][-200:]
    checks = dict(program_complete=program.phase == 'complete', safety=not unsafe,
        finite_samples=bool(rows and all(np.isfinite(v).all() for r in rows for k, v in r.items() if k != 'phase')),
        no_contact_comparison=control_valid, actual_motor_response=motor_changed,
        real_contact_response=bool(physical_contact and obstruction and motor_changed),
        initial_hold=stable('initial_hold'), contact_hold=stable('contact_hold'),
        actual_probe_advance=bool(phases['probe']['samples'] and phases['probe']['root_displacement_m'][0] >= .005),
        stop=bool(stop['samples'] >= 150 and stop['max_command_mps'] <= .001
                  and stop['drift_xy_m'] <= limits['stop_drift_max_m']),
        actual_retract=bool(retract['samples'] and retract['root_displacement_m'][0] <= -.03
                            and max(p[0] for p in retract['palm_displacement_each_m']) <= -.02),
        released_after_retract=bool(len(recovery_tail) >= 200
                                   and min(r['audit_separation_m'] for r in recovery_tail) > .005),
        post_retract_stability=stable('post_retract') and phases['post_retract'].get('drift_xy_m', 1.) <= limits['stop_drift_max_m'])
    return dict(schema='SIM5090_FOUNDATION_CONTACT_RESULT_V1', phases=phases,
                motor_response_vs_no_contact=comparison, physical_response=response,
                checks=checks, capabilities_passed=bool(all(checks.values())),
                stop_reason=program.stop_reason, transitions=program.transitions,
                scope='Single Stage-1 contact hold/STOP/retract trial, not Stage-1 or Stage-2 certification')

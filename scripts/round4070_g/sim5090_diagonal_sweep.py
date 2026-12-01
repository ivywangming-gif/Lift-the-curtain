"""V47 visible-plane diagonal contact, palm turn, continuous sweep and hold.

The original V40 worker/protocol remains available. All action planning here
uses RGB-D, encoder FK and own odometry. Cloth truth is audit/reward only.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sim5090_single_hand_nudge import SingleHandNudgeSkills
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER as N,JOINT_POS_LOWER,JOINT_POS_UPPER
from run_sim5090_v1 import read,write
from sim5090_falcon_foundation_contact import _finite_json


def fit_diagonal(kin,full,reference,offset,hand,point,normal,hand_vertices,scale=1.,task_residual=None):
    """One mirrored skill: reach inward to visible cloth, then sweep outward.

    Bounds and reach checks select a feasible path; they never move the robot
    root or change motor limits. q/reference bias preserves current tracking.
    """
    action=np.zeros(7)if task_residual is None else np.asarray(task_residual,float)
    if action.shape!=(7,)or not np.isfinite(action).all()or np.max(abs(action))>1.000001:raise ValueError('INVALID_BOUNDED_TASK_RESIDUAL')
    sign=1 if hand==0 else -1;sl=slice(7*hand,7*hand+7);names=N[15+7*hand:22+7*hand]
    reference=np.asarray(reference,float);q0=reference[sl].copy();bias=np.array([full[n]for n in names])-q0
    def fk(v):
        qs=full.copy();qs.update(zip(names,v+bias));tt=kin.pose(('left'if hand==0 else'right')+'_rubber_hand',qs)
        return tt[:3,3]+tt[:3,:3]@offset,tt[:3,:3],qs
    origin,r0,_=fk(q0);normal=np.asarray(normal,float);normal/=np.linalg.norm(normal)
    forward=-normal;tangent=np.array([-forward[1],forward[0],0.]);tangent/=np.linalg.norm(tangent)
    gap=float((origin-point)@normal)
    if not -.01<gap<.32:raise ValueError('VISIBLE_CONTACT_SURFACE_OUTSIDE_BOUNDED_WORKSPACE')
    # Inward start is within the future shoulder/torso corridor, not an edge.
    contact=origin+forward*(gap+.018+.015*action[1])-sign*tangent*min((.11+.05*action[0])*scale,.55*abs(origin@tangent))
    endpoint=contact+sign*tangent*((.25+.10*action[2])*scale)+forward*(.025+.015*action[4])
    low=JOINT_POS_LOWER[15+7*hand:22+7*hand]+.035;high=JOINT_POS_UPPER[15+7*hand:22+7*hand]-.035
    other=('right'if hand==0 else'left')+'_rubber_hand';otherpos=kin.pose(other,full)[:3,3]
    path=[reference.copy()];audit=[];q=q0.copy()
    vals,axes=np.linalg.eigh(np.cov(np.asarray(hand_vertices).T));localnormal=axes[:,np.argmin(vals)]
    if (r0@localnormal)@forward<0:localnormal=-localnormal
    for a in np.linspace(0,1,37)[1:]:
        if a<=.45:
            u=a/.45;target=origin+(contact-origin)*u;angle=sign*np.deg2rad(12)*u
        else:
            u=(a-.45)/.55;target=contact+(endpoint-contact)*u+forward*(.012*np.sin(np.pi*u));angle=sign*np.deg2rad(12+(38+20*action[3])*u)
        wanted=Rotation.from_rotvec(np.array([0.,0.,angle])).as_matrix()@r0
        def residual(v):
            xyz,rr,_=fk(v)
            return np.r_[35*(xyz-target),.7*Rotation.from_matrix(wanted.T@rr).as_rotvec(),.06*(v-q0),.03*(v-q)]
        opt=least_squares(residual,np.clip(q,low+1e-8,high-1e-8),bounds=(low,high),max_nfev=140)
        q=opt.x;xyz,rr,qs=fk(q);ref=reference.copy();ref[sl]=q
        minsep=float(np.linalg.norm(kin.pose(('left'if hand==0 else'right')+'_rubber_hand',qs)[:3,3]-otherpos))
        # Geometric necessary conditions using own fixed hand assets/FK.
        verts=np.asarray(hand_vertices)@rr.T+(xyz-rr@offset)
        audit.append(dict(alpha=float(a),subphase='diagonal_contact'if a<=.45 else'continuous_sweep',target_root_m=target.tolist(),fitted_root_m=xyz.tolist(),error_m=float(np.linalg.norm(xyz-target)),orientation_error_rad=float(np.linalg.norm(Rotation.from_matrix(wanted.T@rr).as_rotvec())),palm_normal_root=(rr@localnormal).tolist(),hand_rotation_root=rr.tolist(),hand_vertices_bounds_root_m=[verts.min(0).tolist(),verts.max(0).tolist()],other_hand_link_separation_m=minsep))
        path.append(ref)
    path=np.array(path);arc=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
    valid=max(a['error_m']for a in audit)<.012 and min(a['other_hand_link_separation_m']for a in audit)>.12
    return dict(path=path,arc=arc/max(arc[-1],1e-8),duration_s=max(12.,float(arc[-1]/.12*1.6)),audit=audit,origin=origin,contact=contact,endpoint=endpoint,visible_gap_m=gap,valid=valid,scale=scale)


class DiagonalSweepSkills(SingleHandNudgeSkills):
    def build_task(self,stage):
        super().build_task(stage);self.diagonal_plan=None;self.contact_evidence=[];self.early_return_start=None;self.early_return_from=None
        self.task_residual=None;self.body_residual_odom=np.zeros(2)
        self.initial_return=np.asarray(self.protocol['initial_upper_reference'])

    def start_nudge(self):
        self.capture()
        frontal=self.frontal_observation
        if frontal is None or not self.latest_vision_valid:
            self.abort('DIAGONAL_NO_CURRENT_VISIBLE_CLOTH_PLANE');return
        point=np.asarray(frontal['point']);normal=np.asarray(frontal['normal'])
        if normal[0]>0:normal=-normal
        full=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()));hand=0 if self.protocol['passage_side']=='right'else 1
        vertices=self.hand_vertices[hand]
        if self.protocol.get('diagonal_task_residual_v48'):
            from sim5090_diagonal_residual_model import select
            self.task_residual=select(self,hand,point,normal,vertices)
            forward=-normal;tangent=np.array([-forward[1],forward[0],0.]);tangent/=np.linalg.norm(tangent)
            self.body_residual_odom=(self.odom.pose[:3,:3]@self.gravity_tilt()@tangent)[:2]*((1 if hand==0 else-1)*.04*self.task_residual[6])
        plans=[]
        for scale in (1.,.85,.7):
            try:plan=fit_diagonal(self.kinematics,full,self.upper[0].cpu().numpy(),self.tip_offsets[hand].cpu().numpy(),hand,point,normal,vertices,scale,self.task_residual)
            except ValueError as e:plans.append(dict(scale=scale,error=str(e)));continue
            wall_ok=True
            if self.visual_map is not None:
                m=self.visual_map;pose=self.odom.pose;rotation=pose[:3,:3]@self.gravity_tilt();tangent=np.asarray(m['tangent']);center=np.asarray(m['point'])@tangent
                projected=[]
                for item in plan['audit']:
                    low,high=np.asarray(item['hand_vertices_bounds_root_m']);corners=np.array([[x,y,z]for x in (low[0],high[0])for y in (low[1],high[1])for z in (low[2],high[2])]);projected.extend(((corners@rotation.T+pose[:3,3])@tangent-center).tolist())
                wall_ok=min(projected)>-m['width_m']/2+.06 and max(projected)<m['width_m']/2-.06
                plan['visible_wall_sweep_clearance_m']=float(m['width_m']/2-max(abs(np.asarray(projected))))
            plan['valid']=bool(plan['valid']and wall_ok)
            plans.append(dict(scale=scale,max_error_m=max(a['error_m']for a in plan['audit']),visible_wall_sweep_feasible=wall_ok,valid=plan['valid']))
            if plan['valid']:break
        else:
            write(self.args.run_root/'diagonal_workspace_rejection.json',plans);self.abort('DIAGONAL_WORKSPACE_OR_SELF_CLEARANCE_REJECTED');return
        self.diagonal_plan=plan;self.nudge_path=plan['path'];self.nudge_arc=plan['arc'];self.nudge_duration=plan['duration_s'];self.nudge_audit=plan['audit'];self.nudge_origin=plan['origin'];self.nudge_hand=hand;self.nudge_start=self.elapsed*self.dt
        pose=self.odom.pose;tilt=self.gravity_tilt();self.operation_plane_odom=dict(point=(pose[:3,:3]@tilt@point+pose[:3,3]).tolist(),normal=(pose[:3,:3]@tilt@normal).tolist())
        saved={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in plan.items()}
        write(self.args.run_root/'nudge_ik_plan.json',dict(hand='left'if hand==0 else'right',path=plan['path'].tolist(),arc=plan['arc'].tolist(),duration_s=self.nudge_duration,fit=plan['audit'],version='DIAGONAL_CONTACT_SWEEP_V47',visible_plane_root=dict(point=point.tolist(),normal=normal.tolist()),source_step=self.elapsed,encoder_and_RGBD_only=True,workspace_candidates=plans,**{k:saved[k]for k in ['contact','endpoint','visible_gap_m','scale']}))
        self.transition('nudge','VISIBLE_CLOTH_DIAGONAL_REACH_PALM_TURN_CONTINUOUS_SWEEP')

    def set_feedback_target(self,which):
        super().set_feedback_target(which)
        if which=='pass'and getattr(self,'feedback_leg',None)=='pass':self.feedback_target+=self.body_residual_odom

    def refresh_feedback_target(self):
        controlled_pass=self.protocol.get('nudge_controlled_start')and getattr(self,'feedback_leg',None)=='pass'
        super().refresh_feedback_target()
        if not controlled_pass and getattr(self,'feedback_leg',None)=='pass'and self.feedback_target is not None:self.feedback_target+=self.body_residual_odom

    def desired_upper_reference(self):
        if self.early_return_start is not None:
            a=np.clip((self.elapsed*self.dt-self.early_return_start)/10.,0.,1.);u=.5-.5*np.cos(np.pi*a)
            return self.early_return_from*(1-u)+self.initial_return*u
        return super().desired_upper_reference()

    def commands(self):
        # Parent retains frozen body-relative reference throughout advance.
        # Release after own odometry is comfortably beyond the INITIAL visible
        # plane; never drag cloth to the far PointGoal or consult cloth nodes.
        if self.ready and self.diagonal_plan is not None and self.nudge_completed and self.phase=='normal_pass_advance' and self.early_return_start is None:
            p=np.asarray(self.operation_plane_odom['point']);forward=-np.asarray(self.operation_plane_odom['normal']);progress=float((self.odom.pose[:3,3]-p)@forward)
            if progress>.80+(0. if self.task_residual is None else .20*self.task_residual[5]):
                self.early_return_start=self.elapsed*self.dt;self.early_return_from=self.nudge_reference.copy()
                write(self.args.run_root/'diagonal_release_decision.json',dict(time_s=self.early_return_start,own_odom_past_initial_visible_plane_m=progress,source='Own encoder/IMU foot odometry plus frozen RGBD initial plane; NOT cloth truth or an exact release certificate',duration_s=10.))
        result=super().commands()
        if self.ready and self.diagonal_plan is not None and self.elapsed%4==0:
            full=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()));name=('left'if self.nudge_hand==0 else'right')+'_rubber_hand';tt=self.kinematics.pose(name,full)
            q=self.robot.data.joint_pos[0,self.to_official].cpu().numpy();target=self.target[0].cpu().numpy();effort=self.robot.data.applied_torque[0,self.to_official].cpu().numpy();sl=slice(15+7*self.nudge_hand,22+7*self.nudge_hand)
            self.contact_evidence.append(dict(step=self.elapsed,time_s=self.elapsed*self.dt,phase=self.phase,hand_rotation_root=tt[:3,:3].tolist(),tracking_error_rad=(target[sl]-q[sl]).tolist(),effort_Nm=effort[sl].tolist(),release_started=self.early_return_start is not None))
        return result

    def save_task(self):
        super().save_task();write(self.args.run_root/'diagonal_sweep.json',_finite_json(dict(version='V48'if self.task_residual is not None else'V47',records=self.contact_evidence,release_start_s=self.early_return_start,actual_opening_NOT_certified_by_state_machine=True,no_cloth_truth_in_controller=True)))

        if self.protocol.get('diagonal_task_residual_v48'):
            path=self.args.run_root/'ordinary_skill_result.json';r=read(path);r['single_hand_nudge_v40']['no_PPO']=False;r['diagonal_task_reference_PPO']=dict(checkpoint=self.protocol['diagonal_task_residual_v48'],frozen_original_FALCON=True,task_reference_only=True,physical_protections_unchanged=True);write(path,_finite_json(r))

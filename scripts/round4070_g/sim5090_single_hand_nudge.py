"""Versioned mirrored task-space nudge; frozen FALCON, sensor-only navigation.

Native geometry is restricted to construction, initialization and inherited
safety/outcome audit. IK uses current encoder FK and a smooth bounded path.
Controlled near-candidate starts are explicitly separate from visual navigation.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from run_sim5090_v1 import read,write
from sim5090_ordinary_feedback import FeedbackPassageSkills
from sim5090_falcon_foundation_contact import _finite_json
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER as N,JOINT_POS_LOWER,JOINT_POS_UPPER


def fit_nudge(kin,full,reference,offset,hand,forward,lateral):
    """Maintain q/reference pairing and orientation; no simulator pose input."""
    sl=slice(7*hand,7*hand+7);names=N[15+7*hand:22+7*hand]
    reference=np.asarray(reference);q0=reference[sl].copy()
    bias=np.array([full[n] for n in names])-q0
    def fk(v):
        q=full.copy();q.update(zip(names,v+bias));t=kin.pose(('left' if hand==0 else 'right')+'_rubber_hand',q)
        return t[:3,3]+t[:3,:3]@offset,t[:3,:3]
    origin,orientation=fk(q0);path=[reference.copy()];audit=[];q=q0.copy()
    lo=JOINT_POS_LOWER[15+7*hand:22+7*hand]+.03
    hi=JOINT_POS_UPPER[15+7*hand:22+7*hand]-.03
    for a in np.linspace(0,1,25)[1:]:
        # Reach before sweeping sideways; no contact oracle or cloth state.
        target=origin+np.array([forward*min(1.,a*2),lateral*max(0.,2*a-1),0.])
        def fun(v):
            xyz,rot=fk(v)
            return np.r_[30*(xyz-target),.30*Rotation.from_matrix(orientation.T@rot).as_rotvec(),.06*(v-q0),.02*(v-q)]
        opt=least_squares(fun,np.clip(q,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=120)
        q=opt.x;v=reference.copy();v[sl]=q;path.append(v)
        xyz,rot=fk(q);audit.append(dict(alpha=float(a),target_root_m=target.tolist(),fitted_root_m=xyz.tolist(),error_m=float(np.linalg.norm(xyz-target)),orientation_change_rad=float(np.linalg.norm(Rotation.from_matrix(orientation.T@rot).as_rotvec()))))
    path=np.array(path);arc=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
    duration=max(8.,float(arc[-1]/.12*1.6))
    return path,arc/arc[-1],duration,audit,origin


class SingleHandNudgeSkills(FeedbackPassageSkills):
    def build_task(self,stage):
        super().build_task(stage)
        self.nudge_path=None;self.nudge_audit=[];self.nudge_origin=None
        self.nudge_start=None;self.nudge_completed=False;self.approach_completed=False
        self.nudge_reference=np.asarray(self.protocol['initial_upper_reference']).copy()
        self.nudge_duration=0.;self.nudge_rows=[];self.nudge_return=False;self.obstacle_anchor=None;self.visual_rejections=[];self.side_start_odom=None;self.side_active_commands=0;self.side_displacement=None

    def gravity_tilt(self):
        g=self.robot.data.projected_gravity_b[0].cpu().numpy()
        return Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0.]).as_matrix()

    def map_consistency(self,point,normal,width):
        if self.obstacle_anchor is None:
            # Front corridor is externally instructed; a side-wall front is not it.
            local=self.odom.pose[:3,:3].T@(point-self.odom.pose[:3,3])
            return abs(local[1])<max(.20,.35*abs(local[0]))
        ref=self.obstacle_anchor;n=np.asarray(ref['normal']);tangent=np.asarray(ref['tangent']);delta=point-np.asarray(ref['point'])
        return abs(delta@n)<.12 and abs(delta@tangent)<.15 and abs(width-ref['width_m'])<.18 and abs(normal@n)>np.cos(.20)

    def edge_matches_tracked_obstacle(self,edge):
        if not edge.valid:return False
        tilt=self.gravity_tilt();r=self.odom.pose[:3,:3];center=(edge.left_robot_m+edge.right_robot_m)/2
        return self.map_consistency(r@tilt@center+self.odom.pose[:3,3],r@tilt@np.asarray(edge.plane_normal_robot),float(edge.width_m))

    def tracked_obstacle_prompt(self,k,camera,w,h):
        if self.obstacle_anchor is None:return [w*.5,h*.375]
        point=np.linalg.inv(self.odom.pose)@np.r_[self.obstacle_anchor['point'],1.]
        point[:3]=self.gravity_tilt().T@point[:3];q=np.linalg.inv(camera)@point
        if q[2]<.08:return [w*.5,h*.375]
        uv=k@q[:3];uv=uv[:2]/uv[2]
        return np.clip(uv,[10,10],[w-11,h-11]).tolist()

    def accept_visual_map_candidate(self,m):
        valid=self.map_consistency(np.asarray(m['point']),np.asarray(m['normal']),m['width_m'])
        if valid:
            if self.obstacle_anchor is None:self.obstacle_anchor=dict(m)
        else:self.visual_rejections.append(dict(step=self.elapsed,candidate=m,reason='NOT_SAME_STATIC_FRONT_CURTAIN_DEPTH_MAP'))
        return valid

    def reset(self,ids):
        super().reset(ids)
        if len(ids) and self.protocol.get('nudge_controlled_start'):
            # Curriculum initialization only, never used as visual navigation evidence.
            root=self.robot.data.root_state_w[ids].clone()
            root[:,1]=float(self.protocol['controlled_candidate_y_m'])
            self.robot.write_root_state_to_sim(root,env_ids=ids)

    def start_nudge(self):
        full=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy()))
        hand=0 if self.protocol['passage_side']=='right' else 1
        path,arc,duration,audit,origin=fit_nudge(self.kinematics,full,self.upper[0].cpu().numpy(),self.tip_offsets[hand].cpu().numpy(),hand,self.protocol['nudge_forward_m'],(1 if hand==0 else -1)*self.protocol['nudge_lateral_m'])
        self.nudge_audit=audit;self.nudge_origin=origin;self.nudge_hand=hand
        write(self.args.run_root/'nudge_ik_plan.json',dict(hand=('left' if hand==0 else 'right'),path=path.tolist(),arc=arc.tolist(),duration_s=duration,fit=audit,encoder_only=True,simple_task_space_reference=True,original_falcon=True))
        if max(v['error_m']for v in audit)>.018:
            self.abort('NUDGE_TASKSPACE_IK_UNREACHABLE');return
        self.nudge_path=path;self.nudge_arc=arc;self.nudge_duration=duration;self.nudge_start=self.elapsed*self.dt
        self.transition('nudge','ENCODER_FK_FEASIBLE_SMOOTH_SINGLE_HAND_PATH')

    def refresh_feedback_target(self):
        if self.protocol.get('nudge_controlled_start') and getattr(self,'feedback_leg',None)=='pass':return
        if getattr(self,'feedback_leg',None)=='approach':
            m=self.visual_map
            sign=-1 if self.protocol['passage_side']=='right' else 1
            self.feedback_target=(np.array(m['point'])+np.array(m['normal'])*self.protocol['nudge_stand_off_m']+np.array(m['tangent'])*sign*m['allowance_m'])[:2]
        else:super().refresh_feedback_target()

    def set_feedback_target(self,which):
        if which=='side':self.side_start_odom=self.odom.pose[:3,3].copy()
        if which=='pass' and getattr(self,'feedback_leg',None)=='side' and self.side_start_odom is not None:
            signed=float((self.odom.pose[:3,3]-self.side_start_odom)@np.asarray(self.visual_map['tangent']))*(1 if self.protocol['passage_side']=='left' else -1)
            self.side_displacement=signed
            if self.protocol.get('require_active_side_v45') and (self.side_active_commands==0 or signed<.025):
                self.abort('NO_ACTIVE_VISUAL_SIDE_DISPLACEMENT');return
        if self.protocol.get('nudge_controlled_start') and which=='pass':
            self.feedback_leg='pass';pose=self.odom.pose
            delta=np.asarray(self.protocol.get('curriculum_relative_pointgoal_m',[1.45,0.]))
            self.feedback_target=pose[:2,3]+pose[:2,:2]@delta
            self.feedback_yaw=float(np.arctan2(pose[1,0],pose[0,0]));self.side_reached=True
            write(self.args.run_root/'controlled_pointgoal.json',dict(relative_pointgoal_m=delta.tolist(),source='Explicit curriculum-relative task instruction, NOT a visual map or native pose',navigation_proof=False))
            self.transition('normal_pass_tap','CONTROLLED_CURRICULUM_RELATIVE_POINTGOAL');return
        if which=='pass' and not self.approach_completed:
            self.feedback_leg='approach';self.refresh_feedback_target()
            n=np.array(self.visual_map['normal']);self.feedback_yaw=float(np.arctan2(-n[1],-n[0]))
            self.transition('normal_pass_tap','RGBD_OPERATION_STANDOFF_TARGET')
        else:super().set_feedback_target(which)

    def transition(self,phase,reason):
        if phase=='complete' and getattr(self,'feedback_leg',None)=='approach' and not self.approach_completed:
            self.approach_completed=True;self.start_nudge();return
        if phase=='complete' and self.nudge_completed and not self.nudge_return:
            self.nudge_return=True
            super().transition('nudge_release','OWN_ODOM_GOAL_STOP_THEN_SMOOTH_ARM_RETURN');return
        super().transition(phase,reason)

    def desired_upper_reference(self):
        return self.nudge_reference

    def commands(self):
        if not self.ready:return super().commands()
        t=self.elapsed*self.dt;p=self.protocol
        if self.phase=='settle' and t>=p.get('settle_s',14.):
            if p.get('nudge_controlled_start'):
                self.approach_completed=True
                if self.kind!='empty' and self.visual_map is None:
                    self.capture()
                self.start_nudge()
        if self.phase=='nudge':
            a=np.clip((t-self.nudge_start)/self.nudge_duration,0,1)
            u=.5-.5*np.cos(np.pi*a)
            if p.get('nudge_enabled',True):self.nudge_reference=np.array([np.interp(u,self.nudge_arc,self.nudge_path[:,j])for j in range(14)])
            if a>=1 and t-self.nudge_start>=self.nudge_duration+1.:
                self.nudge_completed=True
                if self.kind=='empty':self.nudge_return=True;self.transition('nudge_release','EMPTY_CHANNEL_MIRROR_ACTION_RETURN')
                else:self.set_feedback_target('pass')
        if self.phase=='nudge_release':
            a=np.clip((t-self.phase_entered)/max(6.,self.nudge_duration),0,1);u=.5+.5*np.cos(np.pi*a)
            if p.get('nudge_enabled',True):self.nudge_reference=np.array([np.interp(u,self.nudge_arc,self.nudge_path[:,j])for j in range(14)])
            if a>=1 and t-self.phase_entered>=max(6.,self.nudge_duration)+3.:self.transition('complete','SMOOTH_NUDGE_RETURN_AND_SETTLE')
        if self.phase in ('nudge','nudge_release') and self.kind!='empty' and self.elapsed-self.last_capture>=40:self.capture()
        result=super().commands()
        if getattr(self,'feedback_leg',None)=='side' and float(self.command[0,:2].norm())>.01:self.side_active_commands+=1
        if self.elapsed%4==0:
            poses=self.encoder_poses();h=getattr(self,'nudge_hand',0);name=('left'if h==0 else'right')+'_rubber_hand';tt=poses[name];tip=tt[:3,3]+tt[:3,:3]@self.tip_offsets[h].cpu().numpy()
            self.nudge_rows.append(dict(step=self.elapsed,time_s=t,phase=self.phase,active_hand='left'if h==0 else'right',tip_root_m=tip.tolist(),reference=self.nudge_reference.tolist(),nudge_enabled=bool(p.get('nudge_enabled',True))))
        return result

    def save_task(self):
        from sim5090_cloth_step_diagnostics import flush
        flush(self)
        super().save_task()
        rpath=self.args.run_root/'ordinary_skill_result.json';r=read(rpath)
        clean=self.phase=='complete' and not self.failures and not self.physical_error and not self.test_error
        r['acceptance']['nudge']=bool(clean and self.nudge_completed and self.protocol.get('nudge_enabled',True))
        if self.kind=='empty':r['acceptance']['side']=bool(clean and self.nudge_completed)
        r['single_hand_nudge_v40']=dict(enabled=self.protocol.get('nudge_enabled',True),nudge_completed=self.nudge_completed,active_hand='left'if self.protocol['passage_side']=='right'else'right',ik_duration_s=self.nudge_duration,controlled_start=bool(self.protocol.get('nudge_controlled_start')),side_active_commands=self.side_active_commands,side_signed_own_displacement_m=self.side_displacement,no_PPO=True,no_traversability_model=True)
        write(rpath,_finite_json(r));write(self.args.run_root/'single_hand_nudge.json',_finite_json(dict(records=self.nudge_rows,ik_audit=self.nudge_audit,complete=self.nudge_completed,visual_rejections=self.visual_rejections,obstacle_anchor=self.obstacle_anchor)))

"""Opt-in R5 scene appearance and sensor assumptions; existing protections stay."""
import numpy as np
from sim5090_core_probe import CoreProbeSkills
from run_sim5090_v1 import read,write

class R5Skills(CoreProbeSkills):
    def commands(self):
        import time
        now=time.perf_counter()
        if hasattr(self,'quality_profile'):
            prior=getattr(self,'quality_previous_command_wall',None)
            if prior is not None:
                phase=self.quality_previous_command_phase
                spans=self.quality_profile.setdefault('phase_loop_wall_s',{})
                spans[phase]=spans.get(phase,0.)+now-prior
            self.quality_previous_command_wall=now
        result=super().commands()
        if hasattr(self,'quality_profile'):
            self.quality_previous_command_phase=str(getattr(self,'phase','initialization'))
            self.quality_profile['phase_loop_timing_scope']='Wall spans between real command updates, including intervening physics, logging and RGB-D. These overlap component timings; never sum them as disjoint A/B/C/D costs.'
        return result

    def capture(self):
        import time
        start=time.perf_counter()
        result=super().capture()
        if hasattr(self,'quality_profile'):
            self.quality_profile['rgbd_capture_processing_wall_s']+=time.perf_counter()-start
            self.quality_profile['rgbd_frames']+=1
        return result

    def constrain_upper_targets(self,target):
        target=super().constrain_upper_targets(target)
        dr=self.protocol.get('r2m_final_dr')
        if not dr or not dr['control_delay_updates']:return target
        # Bounded one-50Hz-update command transport delay; safety STOP/retract
        # bypasses the buffer. The recorded q_cmd remains the actual target.
        prior=getattr(self,'r2m_delayed_target',target).clone()
        self.r2m_delayed_target=target.clone()
        if self.phase in ('retract','final_settle','complete'):
            return target
        return prior

    def build_task(self,stage):
        import time
        build_start=time.perf_counter()
        if read(self.args.standing_protocol).get('core_protocol_data_version','').startswith('R2M_EFFECTIVE_PROBE_V2'):
            self.quality_profile=dict(schema='R2M_HOST_WALL_PROFILING_V1',physics_dt_s=self.dt,
                sim_step_host_wall_s=0.,sim_step_calls=0,rgbd_capture_processing_wall_s=0.,rgbd_frames=0,
                phase_step_host_wall_s={},phase_steps={},synchronization='No extra CUDA synchronization or altered physical step; host API wall time, not GPU kernel-only time')
            original_step=self.sim.step
            def profiled_step(*args,**kwargs):
                begin=time.perf_counter();result=original_step(*args,**kwargs);wall=time.perf_counter()-begin
                p=self.quality_profile;phase=str(getattr(self,'phase','initialization'))
                p['sim_step_host_wall_s']+=wall;p['sim_step_calls']+=1
                p['phase_step_host_wall_s'][phase]=p['phase_step_host_wall_s'].get(phase,0.)+wall
                p['phase_steps'][phase]=p['phase_steps'].get(phase,0)+1
                return result
            self.sim.step=profiled_step
        super().build_task(stage)
        if hasattr(self,'quality_profile'):self.quality_profile['scene_build_parent_wall_s']=time.perf_counter()-build_start
        p=self.protocol;v=p['r5_domain_randomization']['visual']
        self.r5_rng=np.random.default_rng(v['seed'])
        from pxr import UsdShade,UsdGeom,Sdf,Gf,UsdLux
        root='/World/R5Appearance'
        material=UsdShade.Material.Define(stage,root+'/Curtain')
        shader=UsdShade.Shader.Define(stage,root+'/Curtain/Shader');shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v['cloth_rgb']))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(v['roughness'])
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        if not p.get('r5_native_appearance_revision'):
            # Keep the initial already-run matched outer family byte-compatible
            # in appearance. V2 is explicit in later task protocols.
            bound=[];lights=[]
            for info in self.bundle.infos:
                prim=stage.GetPrimAtPath(info.prim_path);UsdShade.MaterialBindingAPI.Apply(prim).Bind(material);bound.append(str(prim.GetPath()))
            for prim in stage.Traverse():
                if prim.HasAPI(UsdLux.LightAPI):
                    api=UsdLux.LightAPI(prim);api.GetIntensityAttr().Set(float(v['light_intensity']))
                    api.GetColorAttr().Set(Gf.Vec3f(*v['light_rgb']));lights.append(str(prim.GetPath()))
            write(self.args.run_root/'r5_native_visual_readback.json',dict(materials=[dict(path=x,bound_material=str(material.GetPath())) for x in bound],
                shader_inputs={a.GetName():str(a.Get()) for a in shader.GetPrim().GetAttributes()},lights=lights,assumptions=v,
                physical_collision_unchanged=True,native_rgbd_required=p.get('core_rgbd_approach',False),appearance_revision='R5_NATIVE_COLOR_V1'))
            return
        # A real native texture and per-vertex UVs, shared by matched outer
        # families. No offline-only recoloring is counted as a rendered scene.
        import cv2
        texture=np.full((128,128,3),255,np.uint8)
        texture[:,(np.arange(128)//12)%2==0]=220
        texture_path=self.args.run_root/'r5_native_stripe_texture.png'
        if not cv2.imwrite(str(texture_path),texture):raise RuntimeError('R5_TEXTURE_WRITE_FAILED')
        reader=UsdShade.Shader.Define(stage,root+'/Curtain/UVReader');reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        tex=UsdShade.Shader.Define(stage,root+'/Curtain/Texture');tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(texture_path))
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        tex.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*v['cloth_rgb'],1.))
        tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
        bound=[]
        for info in self.bundle.infos:
            prim=stage.GetPrimAtPath(info.prim_path)
            mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
            axes=np.argsort(np.ptp(points,axis=0))[-2:];uv=(points[:,axes]-points[:,axes].min(0))/np.maximum(np.ptp(points[:,axes],axis=0),1e-9)
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set([Gf.Vec2f(float(a),float(b)) for a,b in uv])
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material);bound.append(str(prim.GetPath()))
        environment=UsdShade.Material.Define(stage,root+'/Environment')
        es=UsdShade.Shader.Define(stage,root+'/Environment/Shader');es.CreateIdAttr('UsdPreviewSurface')
        es.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(np.asarray(v['cloth_rgb'])*.45+.15).tolist()))
        es.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8)
        environment.CreateSurfaceOutput().ConnectToSource(es.ConnectableAPI(),'surface')
        environment_bound=[]
        for prim in stage.Traverse():
            name=str(prim.GetPath())
            if prim.IsA(UsdGeom.Gprim) and any(s in name for s in ('/Ground/','SideWall','RigidBarrier')):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(environment);environment_bound.append(name)
        lights=[]
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                api=UsdLux.LightAPI(prim)
                api.GetIntensityAttr().Set(float(v['light_intensity']))
                api.GetColorAttr().Set(Gf.Vec3f(*v['light_rgb']));lights.append(str(prim.GetPath()))
        # This is native material/light authoring before the first camera frame.
        write(self.args.run_root/'r5_native_visual_readback.json',dict(
            materials=[dict(path=x,bound_material=str(material.GetPath())) for x in bound],
            shader_inputs={a.GetName():str(a.Get()) for a in shader.GetPrim().GetAttributes()},
            lights=lights,assumptions=v,physical_collision_unchanged=True,texture_path=str(texture_path),
            environment_material_bound=environment_bound,appearance_revision='R5_NATIVE_STRIPES_ENVIRONMENT_V2',
            native_rgbd_required=p.get('core_rgbd_approach',False)))

    def transform_sensor_observation(self,rgb,depth,k,extrinsic):
        """Causal camera corruption, never sent to the traversability model."""
        v=self.protocol['r5_domain_randomization']['visual'];rng=self.r5_rng
        dr=self.protocol.get('r2m_final_dr')
        if dr:
            # Retain real preceding rendered exposures; never synthesize a
            # delayed frame by merely changing its timestamp. Its source FK,
            # gravity and odometry are sampled at the same physical step.
            from collections import deque
            import time
            from scipy.spatial.transform import Rotation
            if not hasattr(self,'r2m_camera_frames'):
                self.r2m_camera_frames=deque(maxlen=4)
                self.r2m_camera_transport=[]
            def pose_with_tilt():
                g=self.robot.data.projected_gravity_b[0].cpu().numpy()
                tilt=Rotation.from_euler('xyz',[np.arctan2(-g[1],-g[2]),np.arcsin(np.clip(g[0],-1,1)),0.]).as_matrix()
                out=self.odom.pose.copy();out[:3,:3]=out[:3,:3]@tilt
                return out
            current_pose=pose_with_tilt()
            sample=dict(rgb=rgb.copy(),depth=depth.copy(),k=k.copy(),fk=extrinsic.copy(),
                joints=dict(zip(self.robot.joint_names,self.robot.data.joint_pos[0].cpu().numpy())),
                pose=current_pose,step=int(self.elapsed),wall_stamp=time.monotonic())
            self.r2m_camera_frames.append(sample)
            delay=int(dr.get('camera_delay_frames',1))
            if delay not in (0,1):raise ValueError('R2M_CAMERA_DELAY_MUST_BE_ZERO_OR_ONE_EXPOSURE')
            source=self.r2m_camera_frames[max(0,len(self.r2m_camera_frames)-1-delay)]
            rgb=source['rgb'].copy();depth=source['depth'].copy();k=source['k'].copy()
            # Reject self pixels at exposure time, with matching old encoders.
            # Current-pose self rejection remains an additional conservative
            # filter in the generic perception path.
            if hasattr(self,'self_mask'):
                kept,_=self.self_mask(depth,k,source['fk'],np.isfinite(depth),source['joints'])
                depth[~kept]=np.nan
            compensation=np.linalg.inv(current_pose)@source['pose']
            extrinsic=compensation@source['fk']
            age=(int(self.elapsed)-source['step'])*self.dt
            self.perception_frame_metadata=dict(revision='R2M_CAUSAL_RGBD_TRANSPORT_V1',
                exposure_step=source['step'],delivery_step=int(self.elapsed),
                exposure_simulation_time_s=source['step']*self.dt,simulation_age_s=age,
                exposure_monotonic_s=source['wall_stamp'],wall_age_s=time.monotonic()-source['wall_stamp'],
                requested_delay_frames=delay,warmup=len(self.r2m_camera_frames)<=delay,
                stale=age>.200001,source_encoder_self_mask=True,
                old_camera_to_current_robot=extrinsic.tolist(),
                motion_compensation='Encoder FK, IMU gravity and foot odometry; no native pose',
                timestamp_semantics='Freshness stamp equals processing wall-clock minus measured simulation exposure age; original clocks retained separately')
            self.r2m_camera_transport.append(self.perception_frame_metadata.copy())
        rgb=np.clip(rgb.astype(float)*v['exposure']+rng.normal(0,v['rgb_noise_std'],rgb.shape),0,255).astype(np.uint8)
        depth=depth.copy();valid=np.isfinite(depth)
        depth[valid]+=rng.normal(0,v['depth_noise_std_m'],valid.sum())
        depth[rng.random(depth.shape)<v['depth_dropout']]=np.nan
        # Declared small calibration assumptions, applied to the perception
        # estimate, not actual native camera pose or simulator robot pose.
        k=k.copy();k[0,0]*=v['focal_scale'];k[1,1]*=v['focal_scale']
        if dr:
            from scipy.spatial.transform import Rotation
            extrinsic=extrinsic.copy()
            extrinsic[:3,3]+=np.asarray(dr['camera_translation_error_m'])
            extrinsic[:3,:3]=extrinsic[:3,:3]@Rotation.from_rotvec(dr['camera_rotation_error_rad']).as_matrix()
            # Correlated rectangular depth loss, in addition to existing
            # per-pixel noise/dropout. This changes actual perception inputs.
            if dr['depth_patch_missing']:
                h,w=depth.shape;y=int(h*.40);x=int(w*.48)
                depth[y:y+max(1,h//25),x:x+max(1,w//25)]=np.nan
        return rgb,depth,k,extrinsic

    def save_task(self):
        super().save_task()
        if hasattr(self,'quality_profile'):
            self.quality_profile['vision_timing_records']=[{k:r.get(k) for k in ('capture_latency_s','inference_latency_s','total_latency_s')} for r in self.visual_records]
            write(self.args.run_root/'quality_wall_profile.json',self.quality_profile)
        raw=read(self.args.run_root/'ordinary_skill_result.json')
        write(self.args.run_root/'r5_execution_scope.json',dict(revision='EXPA_R5_FINAL_V1',
            original_falcon=True,no_new_PPO=True,domain_randomization=self.protocol['r5_domain_randomization'],
            rgbd_approach_requested=self.protocol.get('core_rgbd_approach',False),
            actual_visual_frames=len(self.visual_records),actual_steps=raw['native_steps'],
            controller='independent reference' if self.core_online is None else self.core_online.method))
        if self.protocol.get('r2m_final_dr'):
            write(self.args.run_root/'r2m_final_dr_execution.json',dict(
                applied=self.protocol['r2m_final_dr'],actual_steps=raw['native_steps'],
                actual_mass_scale=self.args.robot_mass_scale,
                camera_frames=len(self.visual_records),
                observation_revision='R2M_PROPRIO_SENSOR_ASSUMPTIONS_V1',
                control_delay_scope='actual PD targets, one 20ms update except safety retract/stop',
                camera_delay_randomization_implemented=True,
                camera_transport=getattr(self,'r2m_camera_transport',[]),
                feedback_depth_uses_same_corrupted_exposure=True,
                physics_task_clean=not bool(raw.get('physical_error') or raw.get('technical_error') or raw.get('failures')),
                probe_completed=bool(self.core_probe_done),
                task_phase=raw.get('phase'),
                hardware_calibrated=False))

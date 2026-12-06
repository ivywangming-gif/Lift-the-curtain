"""Opt-in R5 scene appearance and sensor assumptions; existing protections stay."""
import numpy as np
from sim5090_core_probe import CoreProbeSkills
from run_sim5090_v1 import read,write

class R5Skills(CoreProbeSkills):
    def build_task(self,stage):
        super().build_task(stage)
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
        rgb=np.clip(rgb.astype(float)*v['exposure']+rng.normal(0,v['rgb_noise_std'],rgb.shape),0,255).astype(np.uint8)
        depth=depth.copy();valid=np.isfinite(depth)
        depth[valid]+=rng.normal(0,v['depth_noise_std_m'],valid.sum())
        depth[rng.random(depth.shape)<v['depth_dropout']]=np.nan
        # Declared small calibration assumptions, applied to the perception
        # estimate, not actual native camera pose or simulator robot pose.
        k=k.copy();k[0,0]*=v['focal_scale'];k[1,1]*=v['focal_scale']
        return rgb,depth,k,extrinsic

    def save_task(self):
        super().save_task()
        raw=read(self.args.run_root/'ordinary_skill_result.json')
        write(self.args.run_root/'r5_execution_scope.json',dict(revision='EXPA_R5_FINAL_V1',
            original_falcon=True,no_new_PPO=True,domain_randomization=self.protocol['r5_domain_randomization'],
            rgbd_approach_requested=self.protocol.get('core_rgbd_approach',False),
            actual_visual_frames=len(self.visual_records),actual_steps=raw['native_steps'],
            controller='independent reference' if self.core_online is None else self.core_online.method))

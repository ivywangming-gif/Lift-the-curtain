"""Independent rail-only / attached-cloth paired native force test. No robot."""
import argparse,time
from pathlib import Path
import numpy as np
from run_sim5090_v1 import read,write,sha


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser();parser.add_argument('--scene-config',required=True);parser.add_argument('--mode',choices=('rail_only','attached_cloth','attached_cloth_cameras_v2','attached_with_jambs_v2','attached_jamb_clearance_v2','attached_cloth_cameras_v3','attached_with_jambs_v3','attached_jamb_clearance_v3','attached_cloth_extension_v4','attached_with_jambs_v4','attached_jamb_clearance_v4'),required=True);parser.add_argument('--output',required=True)
    AppLauncher.add_app_launcher_args(parser);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise ValueError('NO_IDENTICAL_DIAGNOSTIC_RETRY')
    args.enable_cameras=True
    app=AppLauncher(args).app
    try:
        import torch
        import isaaclab.sim as sim_utils
        from isaacsim.core.utils.stage import get_current_stage
        from physics_scene_builder import create_scene,array
        from sim5090_falcon_skills import resources
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005,device='cuda:0',render_interval=4,enable_scene_query_support=True))
        stage=get_current_stage();asset=read(args.scene_config);bundle=create_scene(stage,asset['scene_config'],'/World/RailDiagnostic')
        if len(bundle.dynamic_bodies)!=1:raise ValueError('EXPECTED_ONE_REGISTERED_RAIL')
        if args.mode.startswith(('attached_with_jambs_','attached_jamb_clearance_')):
            from pxr import UsdGeom,UsdPhysics,Gf
            g=asset['scene_config']['geometry'];w=g['width_m'];height=2.1 if args.mode.startswith('attached_with_jambs_')else 2.
            for sign in(-1,1):
                wall=UsdGeom.Cube.Define(stage,'/World/Jamb'+str(sign).replace('-','Minus'));wall.CreateSizeAttr(1.)
                wall.AddTranslateOp().Set(Gf.Vec3d(g['center_x_m'],sign*(w/2+.60),height/2));wall.AddScaleOp().Set(Gf.Vec3d(.16,1.20,height));UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
        if args.mode=='rail_only':
            # A separate diagnostic control, never relabeled as a cloth scene.
            for info in bundle.infos:
                for p in info.attachment_paths:stage.RemovePrim(p)
                stage.RemovePrim(info.prim_path)
        stage.GetRootLayer().Export(str(out/'native_scene.usd'));sim.reset()
        if args.mode!='rail_only':
            import omni.kit.app
            omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.core.experimental.prims',True)
        deform=bundle.make_deformable()if args.mode!='rail_only'else None
        path,body=next(iter(bundle.dynamic_bodies.items()));body.update(.005);origin=array(body.data.root_pos_w)[0].copy()
        rows=[];reason=None;initial=None
        for k in range(600):
            t=k*.005;body.update(.005);pos=array(body.data.root_pos_w)[0];vel=array(body.data.root_lin_vel_w)[0]
            fy=1. if .5<=t<.9 and abs(pos[1]-origin[1])<.08 else 0.
            force=torch.zeros((1,1,3),device='cuda:0');force[0,0,1]=fy
            body.set_external_force_and_torque(force,torch.zeros_like(force),is_global=True);body.write_data_to_sim();sim.step(render=False);body.update(.005)
            pos=array(body.data.root_pos_w)[0];vel=array(body.data.root_lin_vel_w)[0]
            row=dict(time_s=(k+1)*.005,force_y_n=fy,y_m=float(pos[1]),dy_m=float(pos[1]-origin[1]),vy_mps=float(vel[1]),
                force_buffer_y_n=float(body._external_force_b[0,0,1]),has_external_wrench=bool(body.has_external_wrench))
            if deform is not None:
                current=array(deform.get_nodal_positions()[0])[0]
                if initial is None:initial=current.copy()
                top,anchor=bundle.constraint_drifts(current,initial)
                row.update(stretch=bundle.max_neighbor_stretch(current,np.asarray(bundle.aggregate_info.rest_points)),attachment_drift_m=max(top,anchor))
                if row['stretch']>3 or row['attachment_drift_m']>.02:reason='EXISTING_DEFORMABLE_GUARD_LIMIT'
            rows.append(row)
            if k%100==0:
                resources();write(out/'progress.json',dict(native_physics_steps=k+1,mode=args.mode))
            if not np.isfinite(pos).all()or not np.isfinite(vel).all()or np.linalg.norm(vel)>5:reason='NONFINITE_OR_NATIVE_SPEED_LIMIT'
            if reason:break
        peak=max(abs(r['dy_m'])for r in rows)
        write(out/'result.json',dict(schema='EXPA_R4_RAIL_ISOLATION_V1',mode=args.mode,native_physics_steps=len(rows),
            scene_config_sha256=sha(args.scene_config),source_sha256=sha(__file__),force_pulse_y_n=1.,pulse_s=[.5,.9],
            actual_force_steps=sum(r['force_y_n']>0 for r in rows),maximum_displacement_y_m=peak,mobility_observed=peak>=.002,
            failure=reason,robot_present=False,deployment_control=False,rows=rows))
        print(dict(mode=args.mode,physics_steps=len(rows),dy_m=peak,failure=reason),flush=True)
    except BaseException as e:
        import traceback
        write(out/'failure.json',dict(error=type(e).__name__+': '+str(e),traceback=traceback.format_exc()))
        print(traceback.format_exc(),flush=True)
        raise
    finally:
        # Same Lab0.48 STOP-callback repair as the established native worker.
        from isaaclab.sim import SimulationContext
        SimulationContext.clear_instance()
        app.close()


if __name__=='__main__':main()

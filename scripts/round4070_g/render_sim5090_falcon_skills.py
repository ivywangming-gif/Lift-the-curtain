"""1080p three-view diagnostic from actual same-tick native link states.

10 Hz source samples stay 10 Hz. No new physics, interpolated observations or
traversability predictions are manufactured by this renderer.
"""
import argparse
import fcntl
from pathlib import Path
import time
import numpy as np
from run_sim5090_v1 import ROOT, read, sha, write


def render(args, app):
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.utils.stage import open_stage, get_current_stage
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, Gf
    data = np.load(args.source/'native_states.npz', allow_pickle=False)
    config = read(args.source/'run_config.json')
    native = read(args.source/'native_contract.json')
    summary = read(args.source/'summary.json')
    if not open_stage(str(args.source/'scene.usd')):
        raise RuntimeError('NATIVE_USD_REOPEN_FAILED')
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    stage = get_current_stage()
    for i in range(config['num_envs']):
        if i != args.env:
            UsdGeom.Imageable(stage.GetPrimAtPath(f'/World/envs/env_{i}')).MakeInvisible()
    robot = stage.GetPrimAtPath(f'/World/envs/env_{args.env}/Robot')
    by_name = {p.GetName(): p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    transforms = []
    cache = UsdGeom.XformCache()
    cloth_states=None
    cloth_meshes=[]
    cloth_result=None
    if (args.source/'cloth_states.npz').exists():
        import json
        cloth_states=np.load(args.source/'cloth_states.npz',allow_pickle=False)
        if 'time' not in cloth_states.files:
            raise ValueError('Cloth sample timestamps not synchronized; cannot replay')
        cloth_result=read(args.source/'cloth_skill_result.json')
        metadata=json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
        offset=0
        for info in metadata['infos']:
            mesh=UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']))
            inverse=np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim()).GetInverse())
            count=len(info['rest_points'])
            cloth_meshes.append((mesh,offset,count,inverse))
            offset+=count
        if offset!=cloth_states['positions'].shape[1]:
            raise ValueError('Recorded cloth topology mismatch')
    for name in native['body_names']:
        p = by_name[name]
        UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        parent_inverse = cache.GetLocalToWorldTransform(p.GetParent()).GetInverse()
        op = UsdGeom.Xformable(p).MakeMatrixXform()
        transforms.append((op, parent_inverse))
    light = UsdLux.DomeLight.Define(stage, '/World/SkillDome')
    light.CreateIntensityAttr(1000.)
    sun = UsdLux.DistantLight.Define(stage, '/World/SkillSun')
    sun.CreateIntensityAttr(2200.)
    cameras = {}
    for name, resolution in [('main', (1920, 1080)), ('front', (480, 270)), ('hands', (480, 270))]:
        cam = UsdGeom.Camera.Define(stage, '/World/SkillCamera_'+name)
        cam.CreateFocalLengthAttr(24. if name == 'main' else 28.)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))
        op = cam.AddTransformOp()
        product = rep.create.render_product(cam.GetPath().pathString, resolution)
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product])
        cameras[name] = (op, rgb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    temp = args.output.with_name(args.output.stem+'_encoding.mp4')
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), 10., (1920, 1080))
    if not writer.isOpened():
        raise RuntimeError('VIDEO_ENCODER_UNAVAILABLE')
    selected = np.flatnonzero((data['time'] >= args.start_s) & (data['time'] <= args.end_s))
    if not len(selected):
        raise ValueError('NO_ACTUAL_SAMPLES_IN_RANGE')
    root0 = data['root'][selected[0], args.env, :3].astype(float)
    smooth = root0.copy()
    telemetry = read(args.source/'telemetry.json')
    black = 0
    written = 0
    start = time.monotonic()
    try:
        for frame_index, index in enumerate(selected):
            t = float(data['time'][index])
            if cloth_states is not None:
                matches=np.flatnonzero(np.isclose(cloth_states['time'],t,atol=1.e-7,rtol=0))
                if len(matches)!=1:
                    raise ValueError(f'No unique same-step recorded cloth sample at {t}')
                points=cloth_states['positions'][matches[0]]
                for mesh,offset,count,inverse in cloth_meshes:
                    world=points[offset:offset+count]
                    local=(np.c_[world,np.ones(count)]@inverse)[:,:3]
                    mesh.GetPointsAttr().Set(local.astype(np.float32).tolist())
                    mesh.GetExtentAttr().Set([local.min(0).tolist(),local.max(0).tolist()])
            poses = data['body'][index, args.env]
            for (op, parent_inverse), pose in zip(transforms, poses):
                matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(float(pose[3]), Gf.Vec3d(*map(float, pose[4:7]))))
                matrix.SetTranslateOnly(Gf.Vec3d(*map(float, pose[:3])))
                op.Set(matrix*parent_inverse)
            root = data['root'][index, args.env, :3].astype(float)
            smooth += .2*(root-smooth)
            # Lateral following main view sees the entire robot, not its back.
            goals = dict(main=(smooth+[-.35, -3.1, 1.05], smooth+[.08, 0., -.02]),
                         front=(root+[.25, -2.2, .9], root+[.1, 0., -.05]),
                         hands=(root+[.20, -.95, .65], root+[.40, 0., .30]))
            for name, (eye, target) in goals.items():
                cameras[name][0].Set(Gf.Matrix4d().SetLookAt(
                    Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
            # Paused render only: no PhysX step or synthetic cloth motion.
            # Same verified paused app-update path as the existing V5 renderer;
            # Replicator orchestrator.step can deadlock with a paused timeline.
            for _ in range(4):
                app.update()
            views = {}
            for name, (_, rgb) in cameras.items():
                pixels = np.asarray(rgb.get_data())
                if pixels.size == 0:
                    raise RuntimeError('EMPTY_RGB_'+name)
                views[name] = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2BGR)
            canvas = views['main'].copy()
            canvas[50:320, 1420:1900] = views['front']
            canvas[340:610, 1420:1900] = views['hands']
            if np.mean(canvas[::8, ::8].max(2) <= 2) > .98:
                black += 1
            lateral_end=float(config['episode_s'])-4 if config.get('goal_feedback') else 38.
            phase = 'EXTEND' if t < 12 else 'FORWARD' if t < 18 else 'STOP' if t < 21 else 'BACKWARD' if t < 26 else 'STOP' if t < 29 else 'GOAL-LATERAL' if t < lateral_end else 'STOP'
            standing_line=None
            if config.get('task') in ('standing_probe','ordinary_skills'):
                if 'standing_trace' not in locals():standing_trace=np.load(args.source/'standing_trace.npz')
                si=int(np.argmin(abs(standing_trace['time_s']-t)));phase=str(standing_trace['phase'][si]).upper()
                standing_line=f'Height command={standing_trace["height_command"][si]:.3f}m | measured pelvis={standing_trace["root"][si,2]:.3f}m'
            if cloth_states is not None and config.get('task') not in ('standing_probe','ordinary_skills'):
                phase='NEAR-CANDIDATE EXTEND' if t<12 else 'GUARDED FORWARD / CLOTH INTERACTION'
            nearby = [r for r in telemetry if r['env'] == args.env and abs(r['time_s']-t) < .06]
            line = nearby[0] if nearby else None
            label = 'ADAPTED FALCON' if config.get('checkpoint') else 'FROZEN FALCON BASELINE'
            text = [f'{label} | {config.get("actuator_mode", "implicit")} PD | t={t:.1f}s | {phase}',
                'NO TRAVERSABILITY MODEL | 10 Hz actual native states | software simulation',
                'CAPABILITY DIAGNOSTIC; not cloth-passage certification']
            text.append('EPISODE: '+args.source.name)
            if getattr(args,'segment_label',None):text.append(args.segment_label)
            if cloth_states is not None:
                text[2]=f'Recorded robot + cloth | {cloth_result["outcome"]} | all-body passes={cloth_result["actual_repeated_passes"]}'
                text.append(f'Official upper residual={config.get("official_upper_residual",False)} | target slew={config.get("upper_target_rate",.15):.2f} rad/s | near-candidate initialization')
            if line:
                text.append(f'Pelvis={line["pelvis_height_m"]:.3f}m | knees={line["knee_left_rad"]:.2f}/{line["knee_right_rad"]:.2f}rad | lateral error={line["lateral_error_m"]:+.3f}m')
            if standing_line:
                if cloth_states is not None:text[2]='Actual synchronized robot + cloth | standing contact diagnostic; no passage test'
                text.append(standing_line)
                text.append('ORDINARY CURTAIN: XYZ + orientation reference / original residual / commanded full return' if config.get('task')=='ordinary_skills' else 'STANDING PROTOCOL DIAGNOSTIC | 10cm / docking success only if independently verified')
                depth=100*(standing_trace['tip'][si,:,0]-.72)
                text.append(f'Offline fixed-tip depth vs x=.720m: L={depth[0]:+.2f}cm R={depth[1]:+.2f}cm')
                if 'standing_result' not in locals():standing_result=read(args.source/'standing_result.json')
                if config.get('task')=='ordinary_skills':
                    ordinary=read(args.source/'ordinary_skill_result.json')
                    text.append('POST-RUN: '+str(ordinary.get('physical_error') or ordinary.get('technical_error') or 'motion ended; see measured skill checks'))
                    text.append('PARTIAL WORKFLOW / CONTROLLED INITIALIZATION / NOT AUTONOMOUS DOCK OR PASSAGE')
                else:text.append('POST-RUN OUTCOME: '+str(standing_result.get('physical_error') or standing_result.get('technical_incomplete_reason') or ('motion program complete; verify actual retreat' if standing_result['program_complete'] else 'incomplete')))
            for j, message in enumerate(text):
                cv2.putText(canvas, message, (25, 45+30*j), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2, cv2.LINE_AA)
            writer.write(canvas)
            written += 1
            if frame_index % 50 == 0:
                from sim5090_falcon_skills import resources
                resources()
                print('SKILL_VIDEO', written, '/', len(selected), flush=True)
            if time.monotonic()-start > args.wall_limit_s:
                raise RuntimeError('RENDER_WALL_TIME_LIMIT')
    finally:
        writer.release()
    import subprocess
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(temp), '-c:v', 'libx264',
        '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)], check=True, timeout=180)
    cap = cv2.VideoCapture(str(args.output))
    decoded = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[:2] != (1080, 1920):
            raise RuntimeError('WRONG_RESOLUTION')
        decoded += 1
    cap.release()
    if decoded != written or black:
        raise RuntimeError(f'VIDEO_VALIDATION_FAILED {decoded}/{written}, black={black}')
    write(args.output.with_suffix('.json'), dict(status='VERIFIED', frames=decoded, fps=10,
        duration_s=decoded/10, width=1920, height=1080, black_frames=black,
        source=str(args.source), source_states_sha256=sha(args.source/'native_states.npz'),
        source_summary_sha256=sha(args.source/'summary.json'), mp4_sha256=sha(args.output),
        temporal_interpolation=False, actual_physics_reexecuted=False,
        no_traversability_model=True, source_physics_status=summary['status']))
    if cloth_states is not None:
        evidence=read(args.output.with_suffix('.json'))
        evidence.update(source_cloth_states_sha256=sha(args.source/'cloth_states.npz'),
            source_cloth_result_sha256=sha(args.source/'cloth_skill_result.json'),
            same_physics_step_cloth=True,cloth_outcome=cloth_result['outcome'],
            actual_all_body_passes=cloth_result['actual_repeated_passes'])
        write(args.output.with_suffix('.json'),evidence)
    temp.unlink()  # Only our verified encoding intermediate, no old artifact.

def render_sequence(args,app):
    """Explicit separate episodes in one diagnostic; never one fake rollout."""
    import copy,subprocess,cv2
    sequence=read(args.sequence_json);parts=[];start=time.monotonic()
    folder=args.output.parent/(args.output.stem+'_segments');folder.mkdir(exist_ok=False)
    for i,spec in enumerate(sequence['segments']):
        part=copy.copy(args);part.source=Path(spec['source']);part.start_s=spec['start_s'];part.end_s=spec['end_s']
        part.output=folder/f'{i:02d}.mp4';part.segment_label=f'DIAGNOSTIC {i+1}/{len(sequence["segments"])}: '+spec['label']+' | SEPARATE EPISODES'
        part.wall_limit_s=args.wall_limit_s-(time.monotonic()-start)
        render(part,app);parts.append(read(part.output.with_suffix('.json')))
    listing=folder/'concat.txt';listing.write_text(''.join("file '"+str((folder/f'{i:02d}.mp4').resolve())+"'\n" for i in range(len(parts))))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(args.output)],check=True,timeout=180)
    cap=cv2.VideoCapture(str(args.output));count=0;black=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(1080,1920):raise ValueError('COMPOSITE_RESOLUTION')
        black+=bool(np.mean(frame[::8,::8].max(2)<=2)>.98);count+=1
    cap.release()
    if count!=sum(p['frames'] for p in parts) or black:raise ValueError('COMPOSITE_DECODE_FAILED')
    write(args.output.with_suffix('.json'),dict(status='VERIFIED',width=1920,height=1080,fps=10,frames=count,duration_s=count/10,
        black_frames=black,mp4_sha256=sha(args.output),sequence_sha256=sha(args.sequence_json),segments=parts,
        separate_actual_episodes=True,end_to_end_demonstrated=False,temporal_interpolation=False,actual_physics_reexecuted=False,no_traversability_model=True))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path)
    p.add_argument('--sequence-json',type=Path)
    p.add_argument('--env', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start-s', type=float, default=0)
    p.add_argument('--end-s', type=float, default=42)
    p.add_argument('--wall-limit-s', type=float, default=900)
    a=p.parse_args();a.output=a.output.resolve()
    if not a.source and not a.sequence_json:p.error('--source or --sequence-json required')
    if a.source:a.source=a.source.resolve()
    lock_path=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/campaign.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True, enable_cameras=True, device='cuda:0').app
        try:
            render_sequence(a,app) if a.sequence_json else render(a,app)
        finally:
            from isaaclab.sim import SimulationContext
            SimulationContext.clear_instance()
            app.close()

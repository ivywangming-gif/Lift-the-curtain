"""1080p three-view diagnostic from actual same-tick native link states.

10 Hz source samples stay 10 Hz. No new physics, interpolated observations or
traversability predictions are manufactured by this renderer.
"""
import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import time
import numpy as np
from run_sim5090_v1 import ROOT, read, sha, write


def wall_gap_build_audit(path):
    """Build isolated USD walls without stepping or altering the replay stage."""
    from pxr import Usd, UsdGeom
    from isaacsim.core.utils.stage import use_stage
    from physics_scene_builder import create_scene, read_wall_geometry, sample_wall_gap
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    rows = []
    for i, gap in enumerate((.025, .037, .050, .055)):
        spec = dict(scene_id='ENGINEERING_WALL_BUILD_ONLY', material_fidelity='RIGID',
                    scope='ENGINEERING_ONLY', sheets=[], topology={}, physics={},
                    geometry=dict(kind='empty', center_x_m=.72),
                    wall=dict(wall_gap_m=gap, thickness_m=.04, width_m=1.4,
                              height_m=2., center_y_m=0., bottom_z_m=0., fixed=True))
        with use_stage(stage):
            bundle = create_scene(stage, spec, prim_root=f'/World/Gap{i}')
        actual = read_wall_geometry(stage, bundle.evaluation_metadata['wall']['prim_path'])
        built = actual['world_bounds_m']['min'][0] - .72
        if abs(built-gap) > 1e-6 or actual['collision_enabled'] is not True:
            raise ValueError('CONTINUOUS_WALL_GAP_READBACK_FAILED')
        rows.append(dict(requested_m=gap, readback_m=built, geometry=actual))
    samples = [sample_wall_gap(seed) for seed in (7, 41, 5090)]
    if samples != [sample_wall_gap(seed) for seed in (7, 41, 5090)]:
        raise ValueError('WALL_GAP_SAMPLING_NOT_REPRODUCIBLE')
    write(path, dict(scope='USD build/readback only; zero physics steps',
                     rows=rows, sampling=samples, quantization=False))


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
    ordinary = read(args.source/'ordinary_skill_result.json') if (args.source/'ordinary_skill_result.json').exists() else None
    online_trace = None
    online_rows = []
    online_row_times = np.empty(0, dtype=float)
    if getattr(args, 'online_diagnostic', False):
        trace_path = args.source/'online_decision_trace.json'
        if ordinary is None or not trace_path.exists():
            raise ValueError('ONLINE_RENDER_REQUIRES_RECORDED_CONTROLLER_AND_RESULT')
        online_trace = read(trace_path)
        online_rows = online_trace.get('trace', [])
        if not online_rows:
            raise ValueError('ONLINE_RENDER_TRACE_EMPTY')
        online_row_times = np.asarray([float(row['simulation_time_s']) for row in online_rows])
        if np.any(np.diff(online_row_times) < 0):
            raise ValueError('ONLINE_TRACE_TIME_NOT_MONOTONIC')
    ordinary_commands=read(args.source/'ordinary_commands.json')['rows'] if ordinary is not None else []
    control_protocol=read(config['standing_protocol']) if ordinary is not None else {}
    online_scope=control_protocol.get('core_online_controller',{}).get('status',(online_trace or {}).get('scope','DEVELOPMENT ONLINE'))
    if online_scope=='R5_CALIBRATED_DEVELOPMENT_NOT_RISK_CERTIFIED':online_scope='CALIBRATED DEVELOPMENT / RISK NOT CERTIFIED'
    alignment_trace=None
    alignment_path=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_core_v1/alignment_audit_traces'/(args.source.name+'.json')
    if getattr(args,'alignment_diagnostic',False):
        if not alignment_path.exists():raise ValueError('ACTUAL_ALIGNMENT_TRACE_REQUIRED')
        alignment_trace=read(alignment_path)
    feedback=read(args.source/'feedback_navigation.json') if (args.source/'feedback_navigation.json').exists() else {}
    vision=read(args.source/'standing_rgbd_result.json')['records'] if (args.source/'standing_rgbd_result.json').exists() else []
    vision=[v for v in vision if v.get('evidence')]
    nudge_plan=read(args.source/'nudge_ik_plan.json') if (args.source/'nudge_ik_plan.json').exists() else None
    mechanism=None
    if control_protocol.get('diagonal_contact_sweep_v47'):
        candidates=list((args.source.parents[1]/'diagonal_derived_audits').glob(args.source.name+'_'+sha(args.source/'ordinary_skill_result.json')[:12]+'*.json'))
        if candidates:mechanism=read(sorted(candidates,key=lambda p:p.stat().st_mtime)[-1])
    command_times=np.array([c['time_s'] for c in ordinary_commands])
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
    black_views = dict(main=0, front=0, hands=0)
    written = 0
    qa_frames = []
    qa_phases = set()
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
                         front=(root+[1.2, -2.8, .9], root+[.1, 0., -.05]),
                         hands=(root+[.20, -.95, .65], root+[.40, 0., .30]))
            if getattr(args, 'physics_model_diagnostic', False):
                # Fixed world cameras expose pelvis and feet displacement.
                goals = dict(main=(root0+[-.20,-3.1,1.0],root0+[.15,0.,-.05]),
                             front=(root0+[.15,-.10,2.5],root0+[.28,0.,.10]),
                             hands=(root0+[-.35,-.70,.90],root0+[.42,0.,.35]))
            if online_trace is not None and not getattr(args, 'physics_model_diagnostic', False):
                # The old opposite-side oblique camera was hidden behind an
                # opaque curtain. A diagnostic overhead view reveals both
                # hands; recorded states and the deployment camera stay fixed.
                goals['front']=(root+[.20,-.12,2.45],root+[.28,0.,.12])
            if control_protocol.get('diagonal_contact_sweep_v47'):
                # Real saved cloth and robot from above: exposes the inward
                # reach, palm turn and lateral sweep without a cloth-front
                # camera hiding the manipulating hand behind the fabric.
                goals['front']=(root+[1.05,-1.6,1.65],root+[.25,0.,.20])
                goals['hands']=(root+[.18,-.10,1.65],root+[.34,0.,.30])
            if alignment_trace is not None:
                goals['front']=(root+[.35,-.12,2.45],root+[.28,0.,.12])
                goals['hands']=(root+[.02,-1.10,.85],root+[.40,0.,.32])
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
                black_views[name] += int(np.mean(views[name][::8, ::8].max(2) <= 2) > .98)
            canvas = views['main'].copy()
            canvas[50:320, 1420:1900] = views['front']
            canvas[340:610, 1420:1900] = views['hands']
            preceding=[v for v in vision if v['simulation_time_s']<=t+1e-7]
            if preceding:
                record=preceding[-1];path=Path(record['evidence'])
                if 'last_rgbd_path' not in locals() or last_rgbd_path!=path:
                    with np.load(path,allow_pickle=False) as frame:
                        picture=cv2.cvtColor(frame['rgb'],cv2.COLOR_RGB2BGR)
                        mask=frame['mask'].astype(bool)
                        saved_frame={key:frame[key].copy() for key in ('intrinsic','camera_to_robot','robot_to_odometry')}
                        picture[mask]=(picture[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
                    last_rgbd_path=path
                if picture is not None:
                    display_picture=picture
                    if feedback and ordinary_commands:
                        from sim5090_passage_video_overlay import annotate
                        saved_command=ordinary_commands[max(0,min(np.searchsorted(command_times,record['simulation_time_s'],side='right')-1,len(ordinary_commands)-1))]
                        history=feedback.get('map_history',[])
                        maps=[m for m in history if m['source_step']<=record['step']]
                        actual_map=maps[-1] if maps else (feedback.get('map') if not history else None)
                        display_picture=annotate(picture,saved_frame,saved_command,actual_map)
                        if control_protocol.get('single_hand_nudge_v40'):
                            from sim5090_passage_video_overlay import annotate_nudge
                            # Operation goal is shown only after its actual planning step.
                            began=next((v['time_s'] for v in ordinary_commands if v['phase']=='nudge'),float('inf'))
                            display_picture=annotate_nudge(picture,saved_frame,saved_command,actual_map,nudge_plan if record['simulation_time_s']>=began else None)
                    canvas[650:920,1420:1900]=cv2.resize(display_picture,(480,270))
                    rgbd_label=f'ACTUAL RGB-D t={record["simulation_time_s"]:.2f}s'
                    if alignment_trace is not None and t-record['simulation_time_s']>.5:rgbd_label=f'LAST RGB-D KEYFRAME t={record["simulation_time_s"]:.2f}s (HELD)'
                    cv2.putText(canvas,rgbd_label,
                        (1420,645),cv2.FONT_HERSHEY_SIMPLEX,.43 if alignment_trace is not None else .6,(255,255,255),2)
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
                if cloth_states is not None:text[2]='Actual synchronized robot + cloth | result evaluated after run'
                text.append(standing_line)
                text.append('ORDINARY CURTAIN: XYZ + orientation reference / original residual / commanded full return' if config.get('task')=='ordinary_skills' else 'STANDING PROTOCOL DIAGNOSTIC | 10cm / docking success only if independently verified')
                depth=100*(standing_trace['tip'][si,:,0]-.72)
                text.append(f'Offline fixed-tip depth vs x=.720m: L={depth[0]:+.2f}cm R={depth[1]:+.2f}cm')
                if 'standing_result' not in locals():standing_result=read(args.source/'standing_result.json')
                if config.get('task')=='ordinary_skills':
                    error=ordinary.get('physical_error') or ordinary.get('technical_error') or next((f.get('technical_failure') for f in ordinary.get('failures',[]) if f.get('technical_failure')),None)
                    text.append(('TECHNICAL STOP: '+str(error)) if error else 'POST-RUN: '+str(ordinary.get('acceptance')))
                    test=config.get('ordinary_test')
                    text.append('CONTROLLED INITIAL STANCE' if test in ('reach','pass') else 'ONBOARD RGB-D NAVIGATION | actual same episode')
                    timing=control_protocol.get('task_space_reference_speed_mps')
                    policy=control_protocol.get('hand_speed_policy','absolute_world_v1')
                    text.append(f'Test={test} | reference speed={timing if timing else "legacy timing"} m/s | guard={policy}')
                    if ordinary_commands:
                        command=ordinary_commands[max(0,min(np.searchsorted(command_times,t,side='right')-1,len(ordinary_commands)-1))]
                        text.append(f'Reference progress={np.round(command.get("alpha",0),3)} | body command='+str(np.round(command.get('body_command',[0,0,0]),3)))
                    # Compact truthful labels leave the main body's head and
                    # arms visible; details remain in the linked JSON evidence.
                    text=[f'ORIGINAL FALCON | t={t:.2f}s | {phase}',
                          'EPISODE: '+args.source.name,
                          'NO TRAVERSABILITY MODEL | synchronized actual robot + cloth,10Hz',
                          'CONTROLLED INITIAL STANCE' if test in ('reach','pass') else 'ONBOARD RGB-D APPROACH / same actual episode',
                          f'Actual fixed-tip depth: L={depth[0]:+.2f}cm R={depth[1]:+.2f}cm',
                          standing_line,
                          f'Reference: {timing if timing else "legacy"}m/s | {policy}',
                          ('TECHNICAL STOP: '+str(error)) if error else 'POST-RUN ACCEPTED: '+','.join(k for k,v in ordinary.get('acceptance',{}).items() if v)]
                    if feedback:
                        audit=ordinary.get('feedback_v34',{})
                        text=[f'ORIGINAL FALCON | t={t:.2f}s | {phase}',
                              'EPISODE: '+args.source.name,
                              'NO TRAVERSABILITY MODEL | actual synchronized robot + cloth,10Hz',
                              'TASK: '+control_protocol.get('passage_side','unknown').upper()+' CORRIDOR TRAVERSAL / onboard RGB-D + proprioception',
                              'Frozen probe-initial bent elbows | real fixed colliding side walls',
                              standing_line,
                              'Extra hand speed gates: diagnostic only; native motor/physical guards retained',
                              ('ACTUAL TECHNICAL STOP: '+str(error)) if error else 'POST-RUN: program='+str(ordinary.get('phase'))+' / all-body clearance='+str(bool(ordinary.get('full_body_passage_records'))),
                              'POST-RUN wall conservative gap='+str(audit.get('min_wall_aabb_clearance_m'))+'m / contacts='+str(audit.get('native_sidewall_contact_points','not recorded'))]

                    if control_protocol.get('single_hand_nudge_v40'):
                        width=read(config['scene_config'])['scene_config']['geometry']['width_m']
                        text[4]=f'FROZEN FALCON + TASKSPACE IK / NO PPO | width={width:.2f}m | 500g/m2'
                        text.append('CONTROLLED CANDIDATE START (not autonomous side navigation)' if control_protocol.get('nudge_controlled_start') else 'ACTUAL RGB-D side navigation + single-hand nudge')
                    if control_protocol.get('diagonal_contact_sweep_v47'):
                        text.append('V47 DIAGONAL CONTACT / PALM TURN / CONTINUOUS SWEEP / BODY-RELATIVE HOLD')
                        if mechanism:
                            n=mechanism['measures'].get('nudge',{})
                            text.append(f"POST-RUN AUDIT: nudge cloth side={100*n.get('max_cloth_side_m',0):.2f}cm; forward={100*n.get('max_cloth_forward_m',0):.2f}cm")
                            text.append(f"POST-RUN conservative body-corridor clear gain={mechanism['nudge_max_clear_gain_fraction']:.3f}; EFFECTIVE OPENING NOT ESTABLISHED")
                        else:text.append('Opening benefit requires actual cloth/corridor audit; motion completion is insufficient')
                        if control_protocol.get('diagonal_task_residual_v48'):
                            text[4]=f'FROZEN FALCON + BOUNDED TASK-REFERENCE PPO | width={width:.2f}m | 500g/m2'
                        cv2.putText(canvas,'OBLIQUE FULL BODY',(1420,45),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2)
                        cv2.putText(canvas,'OVERHEAD HAND / CLOTH DIAGNOSTIC',(1420,335),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2)

                    if ordinary_commands:text.append(f'Reference progress={np.round(command.get("alpha",0),3)} | executed body command='+str(np.round(command.get('body_command',[0,0,0]),3)))
                    if control_protocol.get('core_protocol')=='CORE_V1':
                        phase=command['phase'] if ordinary_commands else phase
                        text=[f'CORE V1 | ORIGINAL FALCON | t={t:.2f}s | {phase}',
                            'EPISODE: '+args.source.name,
                            'NO TRAVERSABILITY MODEL | OFFLINE STATE REPLAY | actual robot + cloth, 10 Hz',
                            f'Actual fixed-tip depth: L={depth[0]:+.2f}cm R={depth[1]:+.2f}cm',
                            standing_line,
                            'Control protocol: '+control_protocol.get('core_protocol_data_version',control_protocol.get('core_gate_revision','UNRECORDED')),
                            ('POST-RUN STOP: '+str(error)) if error else 'POST-RUN: '+ordinary['phase']+' | all-body crossings='+str(len(ordinary.get('full_body_passage_records',[])))]
                        audit_path=ROOT/'research/round4070_comprehensive_traversability/sim5090_core_v1/GATE_AUDIT_V2.json'
                        if audit_path.exists():
                            audit=read(audit_path)
                            for failure in audit['hand_failures']:
                                if failure['id']==args.source.name:
                                    text.append(f'POST-RUN RAW GUARD t={failure["time_s"]:.3f}s phase={failure["phase"]}')
                                    text.append('Surface |vx|='+str(np.round(failure['max_abs_world_x_mps'],4))+' m/s; legacy limit=0.20')
                                    text.append('Surface norm='+str(np.round(failure['max_surface_norm_mps'],4))+' m/s; legacy limit=0.50')
                        trigger=args.source/'cloth_guard_200hz/trigger.json'
                        if trigger.exists():
                            alert=read(trigger)
                            text.append(f'POST-RUN node-speed ALERT: {alert["node_speed_mps"]:.3f}m/s > legacy5; t={alert["time_s"]:.3f}s')
                            text.append(f'Edge stretch={alert["neighbor_stretch"]:.3f}/3; attachment={1000*max(alert["attachment_drift_m"]):.3f}mm/20')
                        if alignment_trace is None:
                            cv2.putText(canvas,'OVERHEAD BOTH HANDS' if online_trace is not None else 'OBLIQUE FULL BODY',(1420,45),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2)
                            cv2.putText(canvas,'HAND / CLOTH INTERACTION',(1420,335),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2)
                else:text.append('POST-RUN OUTCOME: '+str(standing_result.get('physical_error') or standing_result.get('technical_incomplete_reason') or ('motion program complete; verify actual retreat' if standing_result['program_complete'] else 'incomplete')))
            if alignment_trace is not None:
                ai=int(np.argmin(abs(np.asarray(alignment_trace['time_s'])-t)))
                if abs(alignment_trace['time_s'][ai]-t)>1e-7:raise ValueError('OVERLAY_MUST_MATCH_NATIVE_PHYSICS_TIME')
                ad=np.asarray(alignment_trace['depth_m'][ai])*100;av=np.asarray(alignment_trace['velocity_mps'][ai])[:,0]
                title='CORE V4 BOUNDED BIMANUAL EXPLORATION'if control_protocol.get('core_v4_obstacle_binary')else'PRECONTACT ALIGNMENT AUDIT'
                text=[f'{title} | t={t:.2f}s | {phase}',
                      'EPISODE: '+args.source.name,
                      'ORIGINAL FALCON | NO TRAVERSABILITY MODEL | same recorded robot + cloth',
                      '10 Hz native state replay; no temporal interpolation / no new physics',
                      'Protocol: '+control_protocol.get('core_protocol_data_version',control_protocol.get('core_alignment_revision','BEFORE REPAIR / RGBD V2')),
                      f'Actual fixed-tip depth L/R: {ad[0]:+.2f} / {ad[1]:+.2f} cm',
                      f'Initial L-R depth: {100*alignment_trace["initial_lr_difference_m"]:+.2f} cm',
                      f'Offline body yaw vs original plane: {alignment_trace["yaw_deg"][ai]:+.2f} deg',
                      f'World fixed-tip velocity L/R: {av[0]:+.3f} / {av[1]:+.3f} m/s',
                      standing_line or '',
                      'FIRST CLOTH CONTACT: no exact callback; proximity/response evidence only',
                      ('POST-RUN TECHNICAL STOP: '+str(error)) if error else 'POST-RUN: '+str(ordinary.get('phase'))+' / full return='+str(ordinary.get('acceptance',{}).get('full_return'))]
                if getattr(args,'segment_label',None):text.insert(1,args.segment_label)
                for caption,where in [('OVERHEAD: HEADING / BOTH HANDS',(1420,45)),('FREE-SPACE SIDE: HAND / CLOTH',(1420,335))]:
                    cv2.putText(canvas,caption,where,cv2.FONT_HERSHEY_SIMPLEX,.47,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(canvas,caption,where,cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
            if online_trace is not None:
                probe_start = float(online_row_times[0])
                prediction_index = int(np.searchsorted(online_row_times, t, side='right') - 1)
                if prediction_index >= 0:
                    prediction = online_rows[prediction_index]
                    action = prediction.get('action', 'CONTINUE')
                    probability = prediction.get('p_trav')
                    elapsed_probe = max(0., t - probe_start)
                    probability_text = 'p_trav=NA' if probability is None else f'p_trav={float(probability):.3f}'
                else:
                    prediction = None
                    action = 'NO UPDATE YET'
                    probability_text = 'p_trav=NA'
                    elapsed_probe = 0.
                committed = online_trace.get('committed_decision') or {}
                control_timing = committed.get('control_timing') or {}
                decision_time = committed.get('simulation_time_s')
                stage_text = 'COLLECTING EVIDENCE / NO TERMINAL DECISION' if prediction_index >= 0 else 'NO MODEL UPDATE YET'
                if decision_time is not None and t >= float(decision_time):
                    action = 'COMMITTED ' + str(committed.get('decision', ''))
                    stage_text = f"DECISION COMMITTED @ {float(decision_time):.3f}s"
                    event_labels = (
                        ('t_stop_advance_command', 'STOP COMMAND ISSUED'),
                        ('t_actual_advance_stopped', 'ADVANCE STOPPED'),
                        ('t_retract_start', 'RETRACT STARTED'),
                        ('t_retract_complete', 'RETRACT COMPLETE'),
                    )
                    events = []
                    for key, label in event_labels:
                        event_time = control_timing.get(key)
                        if event_time is not None:
                            events.append((float(event_time), label))
                    for event_time, label in sorted(events):
                        if t >= event_time:
                            stage_text = f'{label} @ {event_time:.3f}s'
                failure_rows = ordinary.get('failures') or []
                failure = next((row for row in failure_rows if row.get('technical_failure')), None)
                if failure and t >= float(failure.get('time_s', float('inf'))):
                    stage_text = 'POST-DECISION PHYSICAL STOP: ' + str(failure['technical_failure'])
                checkpoint = (online_trace.get('fit') or {}).get('checkpoint_sha256')
                method = online_trace.get('comparison_name', online_trace.get('contract', {}).get('method', 'ONLINE'))
                tip_delta = 'FK tip delta: waiting for probe'
                if prediction_index >= 0 and 'standing_trace' in locals():
                    current_index = int(np.searchsorted(standing_trace['time_s'], t, side='right') - 1)
                    probe_index = int(np.searchsorted(standing_trace['time_s'], probe_start, side='left'))
                    if current_index >= 0 and probe_index < len(standing_trace['time_s']):
                        delta_x = 100. * (standing_trace['tip'][current_index, :, 0] -
                                           standing_trace['tip'][probe_index, :, 0])
                        tip_delta = f'FK tip delta world-X from first probe update L/R={delta_x[0]:+.1f}/{delta_x[1]:+.1f}cm'
                text = [
                    f'RECORDED ONLINE CONTROL | {method} | sim t={t:.2f}s | {phase}',
                    str(online_scope)+' | replay of saved real Kit/PhysX states',
                    'NO PHYSICS RE-RUN | online outputs are read from the saved causal trace only',
                    'EPISODE: ' + args.source.name,
                    f'probe elapsed={elapsed_probe:.2f}s | {probability_text} | action={action}',
                    stage_text,
                    tip_delta,
                    ('checkpoint SHA256=' + checkpoint[:16]) if checkpoint else 'frozen rule baseline; no learned checkpoint',
                ]
                if control_protocol.get('experiment_a_controlled_alignment'):
                    mode='RGB-D APPROACHED AND DOCKED' if control_protocol.get('core_rgbd_approach') else 'CONTROLLED_INITIAL_STANCE'
                    text.append(mode+' | A1: early BLOCKED / full-budget PASS only')
                if prediction_index>=0 and 'standing_trace' in locals() and current_index>=0:
                    plane_x=float(read(args.source/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m'])
                    depths=100*(standing_trace['tip'][current_index,:,0]-plane_x)
                    text.append(f'Actual fixed-tip depth vs initial plane L/R={depths[0]:+.1f}/{depths[1]:+.1f}cm')
                if decision_time is not None and t>=float(decision_time):
                    source=committed.get('decision_source')
                    text.append('decision_source='+str(source) if source is not None else
                                'saved decision reason='+str(committed.get('reason'))+'; source field absent')
                if failure and t >= float(failure.get('time_s', float('inf'))):
                    text.append('Task outcome unresolved (U): route stopped by the independent physical guard')
                if getattr(args, 'segment_label', None):
                    text.insert(1, args.segment_label)
            if getattr(args, 'physics_model_diagnostic', False):
                cv2.rectangle(canvas,(1418,23),(1900,49),(24,24,24),-1)
                cv2.putText(canvas,'OVERHEAD / SAVED NATIVE STATES',(1420,45),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2)
                if ordinary is not None:
                    acceptance=ordinary.get('acceptance',{})
                    text.append('POST-RUN full_return='+str(acceptance.get('full_return'))+
                                '; motion_quality='+str(acceptance.get('motion_quality')))
            import textwrap
            wrapped=[line for message in text for line in textwrap.wrap(message,width=90)]
            for j, message in enumerate(wrapped):
                pos=(25,35+26*j)
                cv2.putText(canvas,message,pos,cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(canvas,message,pos,cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            qa_phase=phase.lower()
            if qa_phase=='extend' and ordinary_commands and np.max(command.get('alpha',0))>.5:qa_phase='extend_mid'
            if (frame_index == 0 or frame_index == len(selected)-1 or
                    (qa_phase in ('extend','extend_mid','hold','retract','normal_side_move','normal_pass_advance') and qa_phase not in qa_phases)):
                qa_path=args.output.with_name(args.output.stem+f'_qa_{frame_index:04d}.jpg')
                if not cv2.imwrite(str(qa_path),canvas):raise RuntimeError('VIDEO_QA_IMAGE_WRITE_FAILED')
                qa_frames.append(dict(path=str(qa_path),frame=frame_index,simulation_time_s=t,phase=phase))
                qa_phases.add(qa_phase)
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
    if decoded != written or black or any(black_views.values()):
        raise RuntimeError(f'VIDEO_VALIDATION_FAILED {decoded}/{written}, black={black}, views={black_views}')
    write(args.output.with_suffix('.json'), dict(status='VERIFIED', frames=decoded, fps=10,
        duration_s=decoded/10, width=1920, height=1080, black_frames=black,
        black_frames_each_native_view=black_views,
        actual_frame_qa_images=qa_frames,
        source=str(args.source), source_states_sha256=sha(args.source/'native_states.npz'),
        source_summary_sha256=sha(args.source/'summary.json'), mp4_sha256=sha(args.output),
        temporal_interpolation=False, actual_physics_reexecuted=False,
        no_traversability_model=online_trace is None, source_physics_status=summary['status'],
        recorded_online_trace_sha256=sha(args.source/'online_decision_trace.json') if online_trace is not None else None,
        prediction_overlay_source='saved online_decision_trace.json; causal latest-row-at-or-before-frame' if online_trace is not None else None,
        recorded_online_control=True if online_trace is not None else False,
        rendering_without_physics=True))
    if ordinary is not None:
        evidence=read(args.output.with_suffix('.json'))
        evidence.update(source_ordinary_result_sha256=sha(args.source/'ordinary_skill_result.json'),
            actual_skill_acceptance=ordinary.get('acceptance'),technical_stop=ordinary.get('physical_error') or ordinary.get('technical_error') or next((f.get('technical_failure') for f in ordinary.get('failures',[]) if f.get('technical_failure')),None),
            controlled_initial_stance=(read(args.source/'core_trial_result.json').get('initial_stance')=='CONTROLLED_INITIAL_STANCE')if(args.source/'core_trial_result.json').exists()else config.get('ordinary_test') in ('reach','pass'),
            source_standing_trace_sha256=sha(args.source/'standing_trace.npz'),renderer_sha256=sha(Path(__file__)))
        write(args.output.with_suffix('.json'),evidence)
    if alignment_trace is not None:
        evidence=read(args.output.with_suffix('.json'));evidence.update(alignment_audit_trace_sha256=sha(alignment_path),overhead_heading_diagnostic_view=True,contact_overlay='No exact cloth callback claimed; raw proximity and response remain in audit')
        write(args.output.with_suffix('.json'),evidence)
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
    sequence=read(args.sequence_json);parts=[];cards=[];start=time.monotonic()
    folder=args.output.parent/(args.output.stem+'_segments');folder.mkdir(exist_ok=False)
    for i,spec in enumerate(sequence['segments']):
        part=copy.copy(args);part.source=Path(spec['source']);part.start_s=spec['start_s'];part.end_s=spec['end_s']
        part.output=folder/f'{i:02d}.mp4';part.segment_label=f'DIAGNOSTIC {i+1}/{len(sequence["segments"])}: '+spec['label']+' | SEPARATE EPISODES'
        part.wall_limit_s=args.wall_limit_s-(time.monotonic()-start)
        render(part,app);parts.append(read(part.output.with_suffix('.json')))
        if getattr(args,'online_diagnostic',False):
            result=read(Path(spec['source'])/'ordinary_skill_result.json')
            failure=next((row for row in result.get('failures',[]) if row.get('technical_failure')),None)
            reason=result.get('physical_error') or (failure or {}).get('technical_failure') or result.get('technical_error')
            outcome='U / ROUTE NOT VALIDATED' if reason or not result.get('acceptance',{}).get('passage') else 'PASSAGE VERIFIED'
            execution=Path(spec['source'])/'experiment_a_execution.json'
            if execution.exists():
                ex=read(execution)
                if ex['status']=='DECISION_COMPLETE_AND_RETRACTED':
                    outcome='DECISION COMPLETE AND RETRACTED; BYPASS NOT REQUIRED'
                    reason='Independent reference label: '+str(spec.get('reference_label','U; pending independent proof'))
                elif ex['status']=='DIRECT_PASSAGE_COMPLETE':
                    outcome='DIRECT PASSAGE COMPLETE (independent reference audited separately)'
                    reason='No physical/technical error; see the independent reference audit for the label'
            card=np.full((1080,1920,3),(35,43,52),dtype=np.uint8)
            lines=['POST-RUN PHYSICAL RESULT | '+str(spec.get('online_method') or 'ONLINE METHOD'),
                   outcome,
                   'Independent reference label: '+str(spec.get('reference_label','U / NOT YET ESTABLISHED')),
                   'reason: '+str(reason or 'no independent accepted passage record'),
                   'This is a post-run evidence card, not a physical observation or model input.']
            for line_no,line in enumerate(lines):
                cv2.putText(card,line,(90,330+line_no*92),cv2.FONT_HERSHEY_SIMPLEX,
                            1.15 if line_no<2 else .82,(245,247,250),2,cv2.LINE_AA)
            card_raw=folder/f'{i:02d}_postrun_raw.mp4'
            card_path=folder/f'{i:02d}_postrun.mp4'
            writer=cv2.VideoWriter(str(card_raw),cv2.VideoWriter_fourcc(*'mp4v'),10.,(1920,1080))
            if not writer.isOpened():raise RuntimeError('POSTRUN_CARD_ENCODER_UNAVAILABLE')
            for _ in range(20):writer.write(card)
            writer.release()
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(card_raw),'-an','-c:v','libx264',
                '-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(card_path)],
                check=True,timeout=120)
            card_raw.unlink()
            cards.append(dict(path=str(card_path),frames=20,duration_s=2.,outcome=outcome,reason=reason,
                              post_run_only=True,source_result_sha256=sha(Path(spec['source'])/'ordinary_skill_result.json')))
    listing=folder/'concat.txt'
    entries=[]
    for i in range(len(parts)):
        entries.append("file '"+str((folder/f'{i:02d}.mp4').resolve())+"'\n")
        if cards:entries.append("file '"+str((folder/f'{i:02d}_postrun.mp4').resolve())+"'\n")
    listing.write_text(''.join(entries))
    subprocess.run(['ffmpeg','-nostdin','-v','error','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(args.output)],check=True,timeout=180)
    cap=cv2.VideoCapture(str(args.output));count=0;black=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        if frame.shape[:2]!=(1080,1920):raise ValueError('COMPOSITE_RESOLUTION')
        black+=bool(np.mean(frame[::8,::8].max(2)<=2)>.98);count+=1
    cap.release()
    expected=sum(p['frames'] for p in parts)+sum(card['frames'] for card in cards)
    if count!=expected or black:raise ValueError('COMPOSITE_DECODE_FAILED')
    write(args.output.with_suffix('.json'),dict(status='VERIFIED',width=1920,height=1080,fps=10,frames=count,duration_s=count/10,
        black_frames=black,mp4_sha256=sha(args.output),sequence_sha256=sha(args.sequence_json),segments=parts,postrun_cards=cards,
        separate_actual_episodes=True,end_to_end_demonstrated=False,temporal_interpolation=False,actual_physics_reexecuted=False,
        no_traversability_model=not getattr(args,'online_diagnostic',False),
        recorded_online_prediction_source_only=bool(getattr(args,'online_diagnostic',False))))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path)
    p.add_argument('--sequence-json',type=Path)
    p.add_argument('--env', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start-s', type=float, default=0)
    p.add_argument('--end-s', type=float, default=42)
    p.add_argument('--wall-limit-s', type=float, default=900)
    p.add_argument('--alignment-diagnostic',action='store_true')
    p.add_argument('--online-diagnostic',action='store_true',help='Annotate a replay using only its saved causal online decision trace')
    p.add_argument('--physics-model-diagnostic',action='store_true',help='Fixed world side/full-body, overhead, and hand cameras; saved Native cloth/robot only')
    p.add_argument('--wall-gap-build-audit',type=Path)
    a=p.parse_args();a.output=a.output.resolve()
    if not a.source and not a.sequence_json:p.error('--source or --sequence-json required')
    if a.source:a.source=a.source.resolve()
    base=ROOT/'outputs/round4070_comprehensive_traversability'
    with ExitStack() as locks:
        for lock_path in (base/'sim5090_core_v1/coordinator.lock',
                          base/'sim5090_skills_v1/ordinary_skills_queue.lock',
                          base/'sim5090_v3/campaign.lock'):
            lock=locks.enter_context(lock_path.open('a+'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True, enable_cameras=True, device='cuda:0').app
        try:
            if a.wall_gap_build_audit:
                wall_gap_build_audit(a.wall_gap_build_audit)
            render_sequence(a,app) if a.sequence_json else render(a,app)
        except BaseException as exc:
            # Kit fast shutdown can terminate Python before an exception
            # escaping this finally is printed. Preserve the actual cause.
            import traceback
            traceback.print_exc()
            write(a.output.with_name(a.output.stem+'_failure.json'),dict(
                status='RENDER_FAILED',error=type(exc).__name__+': '+str(exc),
                traceback=traceback.format_exc(),renderer_sha256=sha(Path(__file__))))
            import sys
            sys.stdout.flush();sys.stderr.flush()
            raise
        finally:
            from isaaclab.sim import SimulationContext
            SimulationContext.clear_instance()
            app.close()

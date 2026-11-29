"""Independent task-relative binary reference audit; no old U relabeling."""
import numpy as np
import threading
from datetime import datetime,timezone
from run_sim5090_v1 import ROOT,read,sha,write
from lift_curtain.control.falcon_contract import (JOINT_POS_LOWER,JOINT_POS_UPPER,
    JOINT_VELOCITY_LIMIT,JOINT_EFFORT_LIMIT,JOINT_KP,JOINT_KD)


def audit(run,task):
    dest=run/'reference_audit_v3.json'
    if dest.exists():
        result=read(dest)
        for n,h in result['source_sha256'].items():
            if sha(run/n)!=h:raise ValueError('Audited raw changed')
        return result
    s=read(run/'summary.json')
    files=['summary.json','run_config.json','natural_v5_protocol.json']
    if not (run/'synchronized_bilateral_diagnostic.npz').exists():
        result=dict(label_valid=False,label=None,reason='NO_COMPLETE_NATIVE_RECORD',checks={},source_sha256={n:sha(run/n) for n in files if (run/n).exists()})
        write(dest,result);return result
    with np.load(run/'synchronized_bilateral_diagnostic.npz',allow_pickle=False) as f:
        a={k:f[k] for k in ('step','physics_time_s','q','qdot','q_cmd','pd_effort_proxy','root','base_lin_vel_b','projected_gravity_b','hand_velocity_native','hand_depth_from_surface_m')}
    phases={e['phase'] for e in s.get('motion_phase_events',[])}
    native=read(run/'native_physics_parameter_readback.json')
    checks=dict(no_technical_stop=s.get('hard_stop') is None,
        finite=all(np.isfinite(v).all() for v in a.values()),
        full_200hz_clock=len(a['step'])>1 and np.array_equal(a['step'],np.arange(len(a['step']))) and np.allclose(np.diff(a['physics_time_s']),.005,atol=1e-6),
        position_limits=bool(np.all(a['q']>=JOINT_POS_LOWER-.005) and np.all(a['q']<=JOINT_POS_UPPER+.005)),
        command_limits=bool(np.all(a['q_cmd']>=JOINT_POS_LOWER-.005) and np.all(a['q_cmd']<=JOINT_POS_UPPER+.005)),
        velocity_limits=bool(np.all(abs(a['qdot'])<=JOINT_VELOCITY_LIMIT+.01)),
        effort_limits=bool(np.all(abs(a['pd_effort_proxy'])<=JOINT_EFFORT_LIMIT+.01)),
        effort_recomputed=bool(np.max(abs(JOINT_KP*(a['q_cmd'][:-1]-a['q'][1:])-JOINT_KD*a['qdot'][1:]-a['pd_effort_proxy'][1:]))<1e-4),
        native_parameters=native['status']=='NATIVE_PHYSX_PARAMETERS_MATCH' and native['source_config_sha256']==task['config_sha256'],
        explicit_initial_rerun=s.get('full_initial_state_rerun') is True and not s.get('middle_state_restore_used'),
        required_action_phases={'ARMS_EXTENDED','CENTRAL_PROBE','UNLOAD','REPOSITION','SIDE_EXTEND','SIDE_PROBE','REFERENCE_SETTLE'}.issubset(phases),
        stable_reference_end=s.get('reference_settled') is True,
        only_binary_navigation=s.get('final_navigation_decision') in ('PASSABLE','BLOCKED'))
    recorded=read(run/'steps.json')[:len(a['step'])]
    protected=np.asarray([r['phase'] in ('ARMS_EXTENDED','CENTRAL_PROBE','SIDE_EXTEND','SIDE_PROBE','PASSAGE') for r in recorded])
    protected &= np.max(a['hand_depth_from_surface_m'],axis=1)>=-.05
    velocity=a['hand_velocity_native'][protected]
    checks['native_hand_speed_including_passage']=bool(not len(velocity) or
        (np.max(abs(velocity[:,:,0]))<=.20+1e-6 and np.max(np.linalg.norm(velocity,axis=-1))<=.50+1e-6))
    if task.get('early_probe_s') is not None:
        from sim5090_v5_early_branches import verify_common_prefix
        replay=verify_common_prefix(run,task);write(run/'actual_prefix_replay_verification.json',replay)
        checks['actual_common_prefix_verified']=replay['valid']
    physical_keys=('no_technical_stop','finite','full_200hz_clock','position_limits','command_limits',
        'velocity_limits','effort_limits','effort_recomputed','native_parameters','native_hand_speed_including_passage')
    if (run/'synchronized_cloth_diagnostic.npz').exists() and all(checks[k] for k in physical_keys):
        from audit_sim5090_cloth_v5 import audit as cloth_audit
        library=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
        path=run/'reference_full_cloth_audit_v2.json'
        done=threading.Event()
        def pulse():
            statepath=run.parent.parent/'state.json'
            while not done.wait(5):
                if statepath.exists():
                    state=read(statepath);state.update(status='INDEPENDENT_NATIVE_CLOTH_GEOMETRY_AUDIT',
                        heartbeat_utc=datetime.now(timezone.utc).isoformat(),child_pid=None,audit_run=run.name)
                    write(statepath,state)
        thread=threading.Thread(target=pulse,daemon=True);thread.start()
        try:result=read(path) if path.exists() else cloth_audit(run,library,terminal_reference='terminal_native_body_state.npz')
        finally:done.set();thread.join(1)
        if not path.exists():write(path,result)
        checks['independent_cloth_geometry']=result['status']=='DISCRETE_MIXED_50_200HZ_5MM_CLEAR'
        files+=['synchronized_cloth_diagnostic.npz','reference_full_cloth_audit_v2.json']
    reason=s.get('reference_reason');y=s.get('reference_outcome_pending_independent_audit')
    accepted_reasons={'NATIVE_ALL_BODY_CLEAR_INSIDE_ORIGINAL_WIDTH',
        'ACTUAL_SIDE_PROBE_RIGID_PROTECTIVE_STOP','ACTUAL_REFERENCE_RIGID_PROTECTIVE_STOP',
        'NO_UNUSED_NEGATIVE_REASON'}
    checks['registered_outcome_reason']=reason in accepted_reasons and isinstance(y,bool)
    if y is True:
        proof=s.get('final_native_all_body_clearance') or {}
        checks['all_body_actual_clearance']=bool(proof.get('all_expected_bodies_covered') and
            proof.get('min_world_x_m',-1)>=(s['scene_surface_estimate_x_m']+.10))
        # Actual root must stay within the original legal body corridor during
        # the selected direct traversal; detours never satisfy a passage label.
        steps=read(run/'steps.json');ids=[i for i,r in enumerate(steps[:len(a['root'])]) if r['phase']=='PASSAGE']
        width=s['original_visible_width_m'];target=s['candidate_reposition_target_y_m']
        checks['inside_original_width']=bool(ids and np.max(abs(a['root'][ids,1]))<=width/2-.23+.005 and abs(target)<=width/2-.28+.005)
    valid=all(checks.values())
    physical_valid=all(checks[k] for k in physical_keys) and (not (run/'synchronized_cloth_diagnostic.npz').exists() or checks.get('independent_cloth_geometry',False))
    files+=['synchronized_bilateral_diagnostic.npz','steps.json','native_physics_parameter_readback.json','natural_v5_action_context.npz']
    result=dict(schema='SIM5090_NATURAL_V5_TASK_RELATIVE_REFERENCE_AUDIT_V3',
        label_valid=valid,label=int(y) if valid else None,side=s.get('actual_selected_candidate',task['reference_side']),
        physical_valid=bool(physical_valid),
        checks=checks,reason=reason if valid else ';'.join(k for k,v in checks.items() if not v),
        source_sha256={n:sha(run/n) for n in files},auditor_sha256=sha(__file__),
        label_semantics='Y_ref under the registered frozen robot/action/time/safety protocol; bounded inability is not universal impossibility.',
        early_execution_label=bool(task.get('early_probe_s') is not None),
        label_kind='Y_now' if task.get('early_probe_s') is not None else 'Y_ref',
        prefix_replay_from_initial_state=True,controller_timeout_is_not_negative=True,old_labels_changed=False)
    write(dest,result)
    return result

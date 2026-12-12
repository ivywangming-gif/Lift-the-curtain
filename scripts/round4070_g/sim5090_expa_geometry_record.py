"""Opt-in native cloth/robot truth capture, physically passive and audit only."""
import numpy as np
from run_sim5090_v1 import write, sha


def capture(skill, event=None):
    if not skill.protocol.get('core_geometry_audit_v1') or skill.cloth is None:
        return
    if not hasattr(skill, 'expa_geometry_rows'):
        skill.expa_geometry_rows=[];skill.expa_geometry_chunks=[]
        if skill.protocol.get('recovery_trace_v1'):
            np.save(skill.args.run_root/'recovery_faces.npy',np.concatenate([
                np.asarray(f).reshape(-1,3)+offset
                for f,offset in zip(skill.bundle.faces,skill.bundle.offsets)]))
        skill.expa_geometry_phase=None;skill.expa_geometry_decision=False
    decision=getattr(getattr(skill,'core_online',None),'committed',None)
    changed=skill.phase!=skill.expa_geometry_phase
    committed=bool(decision) and not skill.expa_geometry_decision
    # Full 200Hz actual nodes in interaction/return; phase landmarks elsewhere.
    active=getattr(skill,'core_phase','') in ('ADVANCE','HOLD','RETRACT')
    if not (event or changed or committed or active):return
    from physics_scene_builder import array
    nodes=array(skill.cloth.get_nodal_positions()[0])[0].copy()
    velocity=array(skill.cloth.get_nodal_velocities())[0].copy()
    d=skill.robot.data
    supports=skill.bundle.support_metrics()
    skill.expa_geometry_rows.append(dict(step=np.int64(skill.elapsed),time_s=np.float64(skill.elapsed*skill.dt),
        phase=skill.phase,event=event or ('decision_committed'if committed else 'phase_change'if changed else 'interaction'),
        positions=nodes,velocities=velocity,body_pos=d.body_link_pos_w[0].cpu().numpy().copy(),
        body_quat=d.body_link_quat_w[0].cpu().numpy().copy(),
        reference_progress=skill.core_progress.copy(),motor_hold=skill.core_frozen.copy(),
        dynamic_support_position=np.asarray([s['position_w']for s in supports],dtype=np.float64).reshape(-1,3)))
    skill.expa_geometry_phase=skill.phase;skill.expa_geometry_decision=bool(decision)
    if len(skill.expa_geometry_rows)>=200:flush(skill)


def flush(skill):
    rows=getattr(skill,'expa_geometry_rows',[])
    if not rows:return
    directory=skill.args.run_root/'geometry_audit_states';directory.mkdir(exist_ok=True)
    path=directory/f'chunk_{len(skill.expa_geometry_chunks):05d}.npz'
    with path.with_suffix('.tmp').open('wb')as f:
        np.savez_compressed(f,**{k:np.stack([r[k]for r in rows])for k in rows[0]})
    path.with_suffix('.tmp').replace(path)
    skill.expa_geometry_chunks.append(dict(path=str(path),sha256=sha(path),samples=len(rows)))
    skill.expa_geometry_rows=[]
    write(directory/'index.json',dict(schema='EXPA_ACTUAL_GEOMETRY_STATES_V1',
        physics_dt_s=skill.dt,interaction_sampling_hz=1/skill.dt,
        other_sampling='Initialization and actual phase changes only',
        simulated_nodal_positions=True,authored_rest_mesh_substitution=False,
        simulator_truth_for_offline_audit_only=True,model_input=False,
        dynamic_support_paths=list(skill.bundle.dynamic_bodies),
        chunks=skill.expa_geometry_chunks))

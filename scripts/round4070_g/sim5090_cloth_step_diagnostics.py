"""200Hz native cloth protection values, diagnostic truth NEVER actor inputs."""
from collections import deque
import numpy as np
from run_sim5090_v1 import write,sha

def record_cloth_guard(e,nodes,velocity,drift,stretch):
    if not hasattr(e,'cloth_guard_rows'):
        e.cloth_guard_rows=[];e.cloth_guard_chunks=[];e.cloth_guard_ring=deque(maxlen=60);e.cloth_guard_trigger_saved=False
        root=e.args.run_root/'cloth_guard_200hz';root.mkdir(exist_ok=True)
        np.savez_compressed(root/'native_rest.npz',positions=e.rest,velocities=e.rest_velocity,edges=e.bundle.edges)
        write(root/'contract.json',dict(physics_dt_s=e.dt,native_rest_sha256=sha(root/'native_rest.npz'),thresholds=dict(node_speed_mps=5.,neighbor_stretch=3.,attachment_drift_m=.02),constraints=e.bundle.constraints,material=e.asset['scene_config']['physics'],raw_native_truth_audit_only=True,proximity='Native cloth nodes to actual rigid collision local AABB. Conservative diagnostic; not an exact native contact flag or release certificate.'))
    speed=np.linalg.norm(velocity,axis=1);edges=e.bundle.edges;ratios=np.linalg.norm(nodes[edges[:,0]]-nodes[edges[:,1]],axis=1)/np.maximum(np.linalg.norm(e.rest[edges[:,0]]-e.rest[edges[:,1]],axis=1),1e-9)
    node=int(np.argmax(speed));edge=int(np.argmax(ratios));step=e.elapsed+1
    row=dict(step=np.int64(step),time_s=np.float64(step*e.dt),speed_mps=np.float32(speed[node]),speed_node=np.int32(node),stretch=np.float32(stretch),stretch_edge=np.int32(edge),drift_top_m=np.float32(drift[0]),drift_other_m=np.float32(drift[1]),speed_trigger=bool(speed[node]>5),stretch_trigger=bool(stretch>3),attachment_trigger=bool(max(drift)>.02))
    # Native geometry proximity is diagnostic only, not an exact contact flag.
    # All physical-step positions/timestamps align with the inherited guard.
    from collision_clearance import _rotations
    positions=e.robot.data.body_link_pos_w[0].cpu().numpy()
    rotations,_=_rotations(e.robot.data.body_link_quat_w[0].cpu().numpy(),1e-4)
    hand=[np.inf,np.inf];body=np.inf
    for part in e.parts:
        index=part['body_index'];local=(nodes-positions[index])@rotations[index]
        low,high=part['geometry']['aabb']
        gap=float(np.linalg.norm(np.maximum(np.maximum(low-local,local-high),0.),axis=1).min())
        name=part['body_name']
        if name=='left_rubber_hand':hand[0]=min(hand[0],gap)
        elif name=='right_rubber_hand':hand[1]=min(hand[1],gap)
        else:body=min(body,gap)
    row.update(hand_left_node_aabb_gap_m=hand[0],hand_right_node_aabb_gap_m=hand[1],other_body_node_aabb_gap_m=body,phase=str(e.phase))
    e.cloth_guard_rows.append(row)
    # Exact physical-step window includes native solver velocities and positions.
    e.cloth_guard_ring.append((step,nodes.copy(),velocity.copy()))
    if any(row[k]for k in ['speed_trigger','stretch_trigger','attachment_trigger']) and not e.cloth_guard_trigger_saved:
        root=e.args.run_root/'cloth_guard_200hz'
        np.savez_compressed(root/'trigger_window.npz',step=[r[0]for r in e.cloth_guard_ring],positions=np.stack([r[1]for r in e.cloth_guard_ring]),velocities=np.stack([r[2]for r in e.cloth_guard_ring]),rest=e.rest)
        write(root/'trigger.json',dict(step=step,time_s=step*e.dt,node_speed_mps=float(speed[node]),speed_node=node,node_position_m=nodes[node].tolist(),node_velocity_mps=velocity[node].tolist(),neighbor_stretch=float(stretch),stretch_edge_vertex_indices=edges[edge].tolist(),attachment_drift_m=list(map(float,drift)),triggered=[k for k in ['speed_trigger','stretch_trigger','attachment_trigger']if row[k]],phase=e.phase,original_thresholds_unchanged=True))
        e.cloth_guard_trigger_saved=True
    if len(e.cloth_guard_rows)>=400:flush(e)

def flush(e):
    rows=getattr(e,'cloth_guard_rows',[])
    if not rows:return
    path=e.args.run_root/'cloth_guard_200hz'/f'chunk_{len(e.cloth_guard_chunks):05d}.npz'
    np.savez_compressed(path,**{k:np.array([r[k]for r in rows])for k in rows[0]})
    e.cloth_guard_chunks.append(dict(path=str(path),samples=len(rows),sha256=sha(path)));e.cloth_guard_rows=[]
    write(path.parent/'index.json',dict(physics_hz=1/e.dt,chunks=e.cloth_guard_chunks,unfiltered=True,trigger_saved=e.cloth_guard_trigger_saved))

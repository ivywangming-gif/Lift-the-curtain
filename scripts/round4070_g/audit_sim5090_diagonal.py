"""Read-only V47 mechanism evaluation, actual cloth triangles + body history.

The conservative YZ union over ALL X cannot reward simple forward pushing.
Robot-release evidence and subsequent cloth faults are reported separately.
"""
import argparse,json
from pathlib import Path
import numpy as np
from collections import Counter
from scipy.spatial.transform import Rotation
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now
from sim5090_opening_reward import projected_clear_fraction
from audit_sim5090_nudge_interaction import enable_cpu_usd
from audit_sim5090_cloth import bind_library,prepared_parts,world_aabb,relation_at_tolerance
from collision_clearance import _rotations

def audit(run):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(run/'g1_safety_scene.usd'));binding=json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'));faces=[];offset=0
    for info in binding['infos']:
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']));faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+offset).tolist());offset+=len(info['rest_points'])
    faces=np.asarray(faces);body=dict(np.load(run/'standing_trace.npz'));cloth=dict(np.load(run/'cloth_states.npz'));config=read(run/'run_config.json');p=read(config['standing_protocol']);result=read(run/'ordinary_skill_result.json')
    library=bind_library(run,OUT.parent/'sim5090_v2/native_calibration01/native_collision_library_5090.json');parts=prepared_parts(library)
    penetration=Counter();penetration_witnesses=[]
    active=0 if p['passage_side']=='right'else 1;starts=np.flatnonzero(body['phase']=='nudge');start=int(starts[0])if len(starts)else 0
    # Evaluation corridor fixed at the REAL pre-operation pose, never supplied
    # to actor. Original material/geometry remain unchanged.
    center=float(body['root'][start,1]);rootrot=Rotation.from_quat(body['root'][:,[4,5,6,3]]).as_matrix();localtip=np.einsum('tji,thj->thi',rootrot,body['tip']-body['root'][:,:3,None].transpose(0,2,1))
    initial_cloth=int(np.searchsorted(cloth['step'],body['step'][start]))-1;initial_cloth=max(0,initial_cloth)
    initial_nodes=cloth['positions'][initial_cloth];rows=[]
    for j,step in enumerate(cloth['step']):
        i=np.searchsorted(body['step'],step)
        if i>=len(body['step'])or body['step'][i]!=step:raise ValueError('NONIDENTICAL_NATIVE_PHYSICS_CLOCK')
        nodes=cloth['positions'][j];delta=nodes-initial_nodes
        # Existing native collider mathematics/tolerance, adapted read-only to
        # the actual saved 10Hz clock. Never reward a geometric pass-through.
        rr,_=_rotations(body['body_quat'][i],1e-4);tri=nodes[faces];lo=tri.min(1);hi=tri.max(1)
        for part,geom in parts:
            b=part['body_index'];pos=body['body_pos'][i,b];low,high=world_aabb(geom['aabb'],rr[b],pos)
            ids=np.flatnonzero(np.all(hi>=low,axis=1)&np.all(lo<=high,axis=1))
            if not len(ids):continue
            local=(tri[ids]-pos)@rr[b]
            if geom['type']=='convex':
                plane=geom['planes'];distance=np.einsum('tvk,pk->tvp',local,plane[:,:3])+plane[:,3]
                possible=np.all(distance.min(1)<-.005-1e-9,axis=1);local=local[possible];ids=ids[possible]
            for face,triangle in zip(ids,local):
                status,relation=relation_at_tolerance(triangle,geom,part['exact_intersection_allowed']);penetration[status]+=1
                if status!='EXCLUDES_PENETRATION_BEYOND_TOLERANCE'and len(penetration_witnesses)<30:penetration_witnesses.append(dict(step=int(step),time_s=float(cloth['time'][j]),body=part['body_name'],face=int(face),status=status,depth_m=relation['inner_witness_clearance_m']))
        # Whole shoulder/torso corridor and hand-height strip, both all-x.
        clear=projected_clear_fraction(nodes,faces,center,.76,z_range=(.50,1.45))
        handstrip=projected_clear_fraction(nodes,faces,center,.48,z_range=(.90,1.20))
        rows.append(dict(step=int(step),time_s=float(cloth['time'][j]),phase=str(body['phase'][i]),body_corridor_clear_fraction=clear,hand_height_corridor_clear_fraction=handstrip,active_tip_world_m=body['tip'][i,active].tolist(),active_tip_root_m=localtip[i,active].tolist(),max_cloth_signed_lateral_m=float(delta[:,1].max()),min_cloth_signed_lateral_m=float(delta[:,1].min()),max_cloth_forward_m=float(delta[:,0].max()),pelvis_height_m=float(body['root'][i,2]),tilt_rad=float(body['tilt'][i])))
    before=[r for r in rows if r['step']<=body['step'][start]][-5:];nudge=[r for r in rows if r['phase']=='nudge'];advance=[r for r in rows if r['phase']=='normal_pass_advance'];baseline=float(np.mean([r['body_corridor_clear_fraction']for r in before]))if before else None
    measures={}
    for name,selected in [('nudge',nudge),('body_advance',advance)]:
        if selected:measures[name]=dict(samples=len(selected),max_clear_fraction=max(r['body_corridor_clear_fraction']for r in selected),mean_clear_fraction=float(np.mean([r['body_corridor_clear_fraction']for r in selected])),max_hand_height_clear_fraction=max(r['hand_height_corridor_clear_fraction']for r in selected),max_cloth_side_m=max(max(abs(r['max_cloth_signed_lateral_m']),abs(r['min_cloth_signed_lateral_m']))for r in selected),max_cloth_forward_m=max(r['max_cloth_forward_m']for r in selected))
    planpath=run/'nudge_ik_plan.json';plan=read(planpath)if planpath.exists()else None
    decomposition=dict(all_body_crossed=bool(result.get('full_body_passage_records')),program_clean=result['phase']=='complete'and not result.get('failures')and not result.get('physical_error'),physical_error=result.get('physical_error'),cloth_anomaly_after_crossing=False,detachment_before_anomaly_certified=False)
    trigger=run/'cloth_guard_200hz/trigger.json'
    if trigger.exists():
        tr=read(trigger);arrays=[dict(np.load(f))for f in sorted((run/'cloth_guard_200hz').glob('chunk*.npz'))];v={k:np.concatenate([a[k]for a in arrays])for k in arrays[0]};g=np.minimum.reduce([v[k]for k in ['hand_left_node_aabb_gap_m','hand_right_node_aabb_gap_m','other_body_node_aabb_gap_m']]);near=np.flatnonzero(g<=.05)
        decomposition.update(cloth_trigger=tr,cloth_anomaly_after_crossing=decomposition['all_body_crossed'],trigger_node_body_AABB_gap_m=float(g[-1]),last_node_body_AABB_5cm_proximity_s=float(v['time_s'][near[-1]])if len(near)else None,trailing300ms_node_body_AABB_min_gap_m=float(g[-60:].min()),interpretation='Post-crossing cloth anomaly is not automatically robot entanglement or skill failure. Node/AABB separation alone is not exact triangle release proof.')
    # Reuse independently verified triangle/native-envelope audit if available.
    derived=OUT/'nudge_derived_audits';matches=list(derived.glob(run.name+'_'+sha(run/'ordinary_skill_result.json')[:12]+'*.json'))
    if matches:
        native=read(sorted(matches)[-1]);tail=native['records'][-4:]
        decomposition['terminal_5cm_triangle_body_separation']=native['terminal_half_second_separated'];decomposition['detachment_before_anomaly_certified']=bool(trigger.exists()and len(tail)>=4 and all(not r['near_5cm_native_envelope']and r['all_body_past_plane']for r in tail))
    gain=(measures.get('nudge',{}).get('max_clear_fraction',0)-(baseline or 0))
    penetration_status='PHYSICS_INVALID'if penetration['ACTUAL_PENETRATION']else'NOT_VERIFIED'if penetration['OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN']else'DISCRETE_10HZ_5MM_CLEAR'
    return dict(schema='SIM5090_DIAGONAL_ACTUAL_MECHANISM_V47',utc=now(),episode=run.name,method=p.get('nominal_methods_comparison','old'),side=p['passage_side'],width_m=read(config['scene_config'])['scene_config']['geometry']['width_m'],controlled_start=p['nudge_controlled_start'],baseline_corridor_clear_fraction=baseline,measures=measures,nudge_max_clear_gain_fraction=gain,effective_opening_NOT_established_by_hand_motion=True,metric='Conservative2cm all-X actual cloth triangle union with one-cell dilation; fixed pre-operation true body corridor, evaluation ONLY',native_result_decomposition=decomposition,cloth_body_penetration=dict(status=penetration_status,counts=dict(penetration),witnesses=penetration_witnesses,tolerance_m=.005,sampled_hz=10.,continuous_time_not_certified=True),planned_diagonal_contact=plan.get('contact')if plan else None,planned_diagonal_endpoint=plan.get('endpoint')if plan else None,source_sha256={f:sha(run/f)for f in ['ordinary_skill_result.json','standing_trace.npz','cloth_states.npz','g1_safety_scene.usd']},records=rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();enable_cpu_usd();r=audit(a.run);write(a.output,r);print(json.dumps({k:v for k,v in r.items()if k not in ['records','source_sha256']},ensure_ascii=False))

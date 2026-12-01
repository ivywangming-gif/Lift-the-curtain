"""Recorded native cloth/robot interaction and release; CPU USD, no simulation."""
import argparse,copy,json,os,sys
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha
from audit_sim5090_cloth import bind_library,prepared_parts,world_aabb
from collision_clearance import actual_collider_min_world_x,_rotations
from collision_geometry import triangle_collider_relation

def enable_cpu_usd():
    try:from pxr import Usd,UsdGeom
    except ImportError:
        if os.environ.get('SIM5090_AUDIT_USD_CPU'):raise
        root=next(Path(sys.prefix).glob('lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*/pxr/Usd/__init__.py')).parents[2]
        env=os.environ.copy();env['SIM5090_AUDIT_USD_CPU']='1';env['LD_LIBRARY_PATH']=str(Path(sys.prefix)/'lib')+':'+str(root/'bin')+':'+env.get('LD_LIBRARY_PATH','');env['PYTHONPATH']=str(root)+':'+env.get('PYTHONPATH','')
        os.execve(sys.executable,[sys.executable]+sys.argv,env)

def audit(run):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(run/'g1_safety_scene.usd'));binding=json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
    faces=[];offset=0
    for info in binding['infos']:
        mesh=UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']));faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+offset).tolist());offset+=len(info['rest_points'])
    faces=np.array(faces);lib=bind_library(run,ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json');parts=prepared_parts(lib)
    robot=dict(np.load(run/'standing_trace.npz'));cloth=dict(np.load(run/'cloth_states.npz'));config=read(run/'run_config.json');width=read(config['scene_config'])['scene_config']['geometry']['width_m']
    inflate=.05;prepared=[]
    for part,geom in parts:
        g=copy.deepcopy(geom);g['aabb']=g['aabb']+np.array([[-inflate]*3,[inflate]*3])
        if g['type']=='convex':g['planes'][:,3]-=inflate
        elif g['type']=='sphere':g['radius']+=inflate
        else:g['radius']+=inflate;g['half_height']+=inflate
        prepared.append((part,g))
    rest=np.load(run/'cloth_guard_200hz/native_rest.npz')['positions']
    construction=dict(actual_rest_node_count=len(rest),actual_rest_width_m=float(np.ptp(rest[:,1])),actual_rest_height_m=float(np.ptp(rest[:,2])),native_rest_sha256=sha(run/'cloth_guard_200hz/native_rest.npz'),static_wall_collision_enabled={},native_material_attributes={})
    from pxr import UsdPhysics
    for wall in ('Right','Left'):
        prim=stage.GetPrimAtPath('/World/OrdinarySideWall'+wall)
        construction['static_wall_collision_enabled'][wall]=bool(prim.HasAPI(UsdPhysics.CollisionAPI)and prim.GetAttribute('physics:collisionEnabled').Get()is not False)
    for prim in stage.Traverse():
        if 'PhysicsMaterial' in str(prim.GetPath()):
            construction['native_material_attributes'][str(prim.GetPath())]={a.GetName():str(a.Get())for a in prim.GetAttributes()if any(word in a.GetName().lower()for word in ['density','thickness','friction','damping','stiffness'])}
    construction['source_material']=read(config['scene_config'])['scene_config']['physics']
    rows=[];allparts=[dict(p,geometry=g)for p,g in parts]
    for j,step in enumerate(cloth['step']):
        i=np.searchsorted(robot['step'],step)
        if i==len(robot['step'])or robot['step'][i]!=step:raise ValueError('NO_IDENTICAL_PHYSICS_CLOCK_BODY_STATE')
        pos=robot['body_pos'][i];quat=robot['body_quat'][i];rots,_=_rotations(quat,1e-4);nodes=cloth['positions'][j];tri=nodes[faces];tl=tri.min(1);th=tri.max(1)
        near=[]
        for part,g in prepared:
            b=part['body_index'];low,high=world_aabb(g['aabb'],rots[b],pos[b]);ids=np.flatnonzero(np.all(th>=low,axis=1)&np.all(tl<=high,axis=1))
            if not len(ids):continue
            local=(nodes-pos[b])@rots[b]
            for k in ids:
                relation=triangle_collider_relation(local[faces[k]],g,penetration_tolerance=0.)
                if relation['intersects_closed']:near.append(part['body_name']);break
        c=actual_collider_min_world_x(allparts,pos,quat,expected_body_indices=lib['expected_collision_body_indices'])
        bounds=[world_aabb(g['aabb'],rots[p['body_index']],pos[p['body_index']])for p,g in parts]
        inside=min(b[0][1]for b in bounds)>=-width/2+.05 and max(b[1][1]for b in bounds)<=width/2-.05
        rows.append(dict(step=int(step),time_s=float(cloth['time'][j]),phase=str(robot['phase'][i]),near_5cm_native_envelope=near,all_body_min_x_m=c['min_world_x_m'],inside_actual_width=bool(inside),all_body_past_plane=bool(c['min_world_x_m']>=.82),cloth_behind_full_robot_gap_x_m=float(c['min_world_x_m']-nodes[:,0].max()),cloth_max_x_m=float(nodes[:,0].max()),cloth_min_x_m=float(nodes[:,0].min())))
    contact=[r for r in rows if r['near_5cm_native_envelope']];nudge=[r for r in contact if r['phase']=='nudge'];tail=rows[-6:]
    ids=[j for j,r in enumerate(rows)if r['phase']=='nudge'];nudge_displacement=None
    if ids and ids[0]>0:
        delta=cloth['positions'][ids[-1]]-cloth['positions'][ids[0]-1];nudge_displacement=dict(max_norm_m=float(np.linalg.norm(delta,axis=1).max()),max_forward_x_m=float(delta[:,0].max()),max_left_y_m=float(delta[:,1].max()),min_left_y_m=float(delta[:,1].min()))
    return dict(schema='SIM5090_RECORDED_NATIVE_INTERACTION_RELEASE_V40',episode=run.name,actual_construction=construction,nudge_cloth_displacement=nudge_displacement,physics_clock_exact=True,recorded_hz=10.,proximity_definition='Within5cm inflated native/exterior collision envelope; geometric proximity, not a native force callback. Cloth deformation and matched empty/direct controls are separate evidence.',source_hashes={n:sha(run/n)for n in ['g1_safety_scene.usd','standing_trace.npz','cloth_states.npz']},first_geometric_proximity_s=contact[0]['time_s']if contact else None,last_geometric_proximity_s=contact[-1]['time_s']if contact else None,proximity_duration_sampled_s=len(contact)*.1,pre_body_advance_nudge_contact_samples=len(nudge),terminal_half_second_separated=all(not r['near_5cm_native_envelope']for r in tail),terminal_half_second_all_body_past=all(r['all_body_past_plane']for r in tail),records=rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();enable_cpu_usd();r=audit(a.run);write(a.output,r);print({k:v for k,v in r.items()if k not in ['records','source_hashes','proximity_definition']})

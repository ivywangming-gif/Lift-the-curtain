"""Offline-only evidence. No function in this module is imported by the Native policy."""
import os,sys
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from v3_features import OUT,DATA,LIB,locate,read,write,sha,INHERITED


def barrier(run):
    # Open the saved Sdf layer without composing remote ground or robot references.
    if os.name != 'nt':
        return _read_sdf(run,nullcontext())
    root=next((Path(sys.prefix)/'Lib/site-packages/isaacsim/extscache').glob('omni.usd.libs-*'))
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    if str(root/'bin') not in os.environ['PATH'].split(os.pathsep):
        os.environ['PATH']=str(root/'bin')+os.pathsep+os.environ['PATH']
    return _read_sdf(run,os.add_dll_directory(str(root/'bin')))


def _read_sdf(run,context):
    with context:
        from pxr import Sdf
        layer=Sdf.Layer.FindOrOpen(str(run/'scene.usd'))
        def at(p,key):return np.asarray(p.attributes[key].default,dtype=float)
        def box(p):
            assert p.typeName=='Cube' and 'PhysicsCollisionAPI' in str(p.GetInfo('apiSchemas'))
            assert 'PhysicsRigidBodyAPI' not in str(p.GetInfo('apiSchemas'))
            assert 'physics:collisionEnabled' not in p.attributes or p.attributes['physics:collisionEnabled'].default
            mid=at(p,'xformOp:translate');half=at(p,'size')*at(p,'xformOp:scale')/2
            return np.stack([mid-half,mid+half])
        parent='/World/Bimanual/RigidBarrier';rb=layer.GetPrimAtPath(parent)
        out=dict(scene_usd_sha256=sha(run/'scene.usd'),exists=bool(rb),sealed=False)
        if not rb:return out
        assert 'PhysicsRigidBodyAPI' not in str(rb.GetInfo('apiSchemas')) and np.allclose(at(rb,'xformOp:scale'),1.)
        mesh=layer.GetPrimAtPath(parent+'/geometry/mesh')
        for prim in (mesh,rb):assert prim.attributes['xformOp:orient'].default.GetReal()==1.
        board=at(rb,'xformOp:translate')+box(mesh)
        sides=[box(layer.GetPrimAtPath('/World/OrdinarySideWall'+s)) for s in ('Left','Right')]
        eps=1.e-6
        sealed=bool(board[0,2]<=eps and board[1,2]>=1.99 and board[1,1]>=sides[0][0,1]-eps
            and board[0,1]<=sides[1][1,1]+eps and all(min(b[1,0],board[1,0])>max(b[0,0],board[0,0]) for b in sides))
        actual=read(run/'core_initial_rigid_clearance.json')['actual_front_x_m']
        assert abs(actual-board[0,0])<eps
        return dict(out,sealed=sealed,front_m=actual,board=board.tolist(),sides=np.array(sides).tolist(),
            scope='fixed full-height collider closes the original aperture for upright passage')


def interaction(name):
    run=locate(name);dst=OUT/name;timing=read(dst/'timing.json');stop=timing['cutoff_s']
    barrier_read=barrier(run);asset=read(run/'effective_scene.json')['asset'];spec=asset['scene_config']
    out=dict(barrier=barrier_read,kind=spec['geometry']['kind'],contact_checked=False)
    if out['kind']!='surface':
        write(dst/'interaction.json',out);return out
    lib=read(LIB);parts=[p for p in lib['parts'] if 'rubber_hand' in p['body_name']]
    assert [p['body_name'] for p in parts]==['left_rubber_hand','right_rubber_hand']
    hands=[]
    for p in parts:
        verts=np.asarray(p['vertices_body_m']);hands.append((p['body_index'],verts.min(0),verts.max(0)))
    # Every sampled vertex/centroid is an actual point on the deformed surface.
    # A conservative local hand AABB is a proximity proxy, never a force sensor.
    faces=np.load(run/'recovery_faces.npy');used=np.unique(faces.ravel());gdir=run/'geometry_audit_states'
    index=read(gdir/'index.json');first=None;rows=[];rail=[]
    for chunk in index['chunks']:
        path=gdir/Path(chunk['path']).name;assert sha(path)==chunk['sha256']
        z=dict(np.load(path));
        for j in np.flatnonzero((z['time_s']>=timing['first_20hz_s']-1.e-7)&(z['time_s']<=stop+1.e-7)):
            pts=z['positions'][j];t=float(z['time_s'][j]);handrow=[]
            if first is None:first=pts.copy()
            if z['dynamic_support_position'].shape[1]:rail.append(z['dynamic_support_position'][j])
            dx=pts[:,0]-first[:,0]
            for body,lo,hi in hands:
                origin=z['body_pos'][j,body];rot=Rotation.from_quat(z['body_quat'][j,body,[1,2,3,0]]).as_matrix()
                local=(pts-origin)@rot
                gap=np.linalg.norm(local-np.clip(local,lo,hi),axis=1);dist=gap[used].min()
                if dist>.005 and dist<.035:
                    close=gap<.045;sel=faces[np.any(close[faces],axis=1)]
                    if len(sel):
                        cen=local[sel].mean(1);dist=min(dist,np.linalg.norm(cen-np.clip(cen,lo,hi),axis=1).min())
                near=used[gap[used]<.025]
                high=float(pts[near,0].max()) if len(near) else 0.
                deform=float(dx[near].max()) if len(near) else 0.
                handrow.append([dist,high,deform])
            rows.append([t,*np.asarray(handrow).ravel()])
    values=np.array(rows);t=values[:,0];v=values[:,1:].reshape(-1,2,3)
    assert len(t)==timing['n200'] and np.allclose(np.diff(t),.005)
    def first_at(mask):return float(t[mask][0]) if mask.any() else None
    near=(v[:,:,0]<=.005);dx=v[:,:,2];high=v[:,:,1]
    ma=read(run/'core_native_material_readback.json');ph=spec['physics']
    mats=[r for r in ma['actual_attributes'].values() if 'omniphysics:surfaceThickness' in r]
    assert len(mats)>=1
    for mat in mats:
        for k,vv in [('density','density_kg_m3'),('surfaceThickness','thickness_m'),('staticFriction','static_friction'),('dynamicFriction','dynamic_friction'),('surfaceStretchStiffness','stretch_stiffness'),('surfaceBendStiffness','bend_stiffness')]:
            assert np.isclose(float(mat['omniphysics:'+k]),ph[vv]),(name,k,mat,ph)
    m=read(run/'recovery_metrics.json');actual=read(run/'ordinary_skill_result.json')
    out.update(contact_checked=True,face_count=len(faces),native_materials=len(mats),
        measured_density_times_thickness=float(mats[0]['omniphysics:density'])*float(mats[0]['omniphysics:surfaceThickness']),
        sheet_total_mass_measured=ma['native_sheet_total_mass_read_back'],
        proximity_proxy='actual vertex or face centroid <=5mm from same-step native local rubber hand AABB',
        local_deformation='max forward node displacement relative to first advance sample within 25mm of local hand envelope',
        first_near=[first_at(n) for n in near.T],near_ticks=near.sum(0).tolist(),
        hand_local_dx_mm=(1000*dx.max(0)).tolist(),peak_near_hand_x_m=high.max(0).tolist(),
        first_10mm_s=first_at((dx>=.01).any(1)),first_bilateral_s=first_at(near.all(1)),
        max_edge_ratio=m.get('cloth_max_neighbor_stretch'),attachment_drift_mm=m.get('cloth_max_attachment_drift_mm'),
        rail_probe_span_m=np.ptp(rail,axis=0).tolist() if rail else None,
        interaction_ok=bool(near.any() and dx.max()>=.01),bilateral_10mm=bool(near.any(0).all() and (dx.max(0)>=.01).all()))
    if barrier_read['exists']:
        front=barrier_read['front_m'];band=ph['surface_contact_offset_m']+.005
        out.update(first_contact_band_s=first_at((high>=front-band).any(1)),
                   first_2mm_s=first_at((high>=front-.002).any(1)),
                   min_hand_local_cloth_wall_mm=1000*(front-float(high.max())),
                   independent_rigid_evidence=bool(timing['rigid_frames'] is not None or high.max()>=front-.002))
    write(dst/'interaction.json',out)
    print(name,out['near_ticks'],np.round(out['hand_local_dx_mm'],2),out.get('first_2mm_s'),out.get('min_hand_local_cloth_wall_mm'),barrier_read['sealed'],flush=True)
    return out

if __name__=='__main__':
    for name in sys.argv[1:] or INHERITED+['empty','a_S1','a_S4']:interaction(name)

"""Reject visible robot pixels using encoders and a fixed robot shape model.

No native world pose or obstacle geometry is accepted. This only subtracts
known robot foreground from a real image mask; it never fills occluded cloth.
"""
import numpy as np
from run_sim5090_v1 import read,sha
from sim5090_falcon_foundation import ArmKinematics

class EncoderSelfMask:
    def __init__(self,bank,library,padding_m=.02):
        if sha(library)!=bank['native_library_sha256']:raise ValueError('ROBOT_MODEL_HASH_CHANGED')
        if sha(bank['urdf'])!=bank['urdf_sha256']:raise ValueError('ROBOT_URDF_HASH_CHANGED')
        self.kin=ArmKinematics(bank['urdf']);self.padding=padding_m
        self.parts=[p for p in read(library)['parts'] if any(s in p['body_name'] for s in ('shoulder','elbow','wrist','rubber_hand'))]
        for p in self.parts:
            if p['type']=='convex':
                vertices=np.asarray(p['vertices_body_m']);p['bounds']=(vertices.min(0),vertices.max(0))
    def __call__(self,depth,k,camera_to_robot,mask,joints):
        y,x=np.where(mask & np.isfinite(depth));d=depth[y,x]
        points=np.c_[(x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d]
        points=points@camera_to_robot[:3,:3].T+camera_to_robot[:3,3]
        remove=np.zeros(len(x),bool);poses={}
        for p in self.parts:
            name=p['body_name']
            if name not in poses:poses[name]=self.kin.pose(name,joints)
            t=poses[name];q=(points-t[:3,3])@t[:3,:3];pad=self.padding
            if p['type']=='convex':
                low,high=p['bounds'];candidates=np.flatnonzero(((q>=low-pad)&(q<=high+pad)).all(-1))
                planes=np.asarray(p['planes_body_m']);hit=np.ones(len(candidates),bool);local=q[candidates]
                for plane in planes:
                    hit&=(local*plane[:3]).sum(-1)+plane[3]<=pad*np.linalg.norm(plane[:3])
                inside=np.zeros(len(x),bool);inside[candidates]=hit
            elif p['type']=='sphere':
                inside=np.linalg.norm(q-p['center_body_m'],axis=-1)<=p['radius_m']+pad
            elif p['type']=='cylinder':
                q=q-p['center_body_m'];axis=np.asarray(p['axis_body']);along=q@axis
                radial=np.linalg.norm(q-along[:,None]*axis,axis=-1)
                inside=(abs(along)<=p['half_height_m']+pad)&(radial<=p['radius_m']+pad)
            else:raise ValueError('UNKNOWN_ROBOT_SHAPE')
            remove|=inside
        result=mask.copy();result[y[remove],x[remove]]=False
        return result,int(remove.sum())

    def visible_box(self,depth,k,camera_to_robot,box,joints):
        """Reject detections dominated by measured robot foreground.

        This filters current DINO proposals before SAM. It cannot fill a
        missing detection, change depth values or certify an obstacle.
        """
        h,w=depth.shape;x0,y0,x1,y1=np.asarray(box,dtype=float)
        x0,x1=np.clip([int(np.floor(x0)),int(np.ceil(x1))],0,w)
        y0,y1=np.clip([int(np.floor(y0)),int(np.ceil(y1))],0,h)
        if x1<=x0 or y1<=y0:return False
        mask=np.zeros(depth.shape,bool);mask[y0:y1,x0:x1]=True
        finite=mask & np.isfinite(depth) & (depth>.1)
        if finite.sum()<1500:return False
        kept,_=self(depth,k,camera_to_robot,finite,joints)
        return bool(kept.sum()>=1500 and kept.sum()/finite.sum()>=.5)

    def box_selector(self,depth,k,camera_to_robot,joints,stride=8):
        """Compute robot foreground once on a calibrated sparse pixel grid.

        Only proposal rejection uses this grid. The selected SAM mask still
        receives full-resolution depth/FK rejection and surface validation.
        """
        sampled=depth[::stride,::stride];intrinsic=k.copy();intrinsic[:2]/=stride
        finite=np.isfinite(sampled)&(sampled>.1)
        kept,_=self(sampled,intrinsic,camera_to_robot,finite,joints)
        def accept(box):
            x0,y0,x1,y1=np.asarray(box)/stride;h,w=sampled.shape
            x0,x1=np.clip([int(np.ceil(x0)),int(np.ceil(x1))],0,w)
            y0,y1=np.clip([int(np.ceil(y0)),int(np.ceil(y1))],0,h)
            n=finite[y0:y1,x0:x1].sum();remain=kept[y0:y1,x0:x1].sum()
            return bool(n*stride**2>=1500 and remain*stride**2>=1500 and remain/max(n,1)>=.5)
        return accept

def replay():
    from pathlib import Path
    from run_sim5090_v1 import ROOT,write
    from lift_curtain.perception.rgbd_skill_targets import extract_edges
    out=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1';bank=read(out/'foundation_reference_bank_v2.json')
    lib=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
    filter_mask=EncoderSelfMask(bank,lib);rows=[]
    for run in ('technical_v30_rgbd_static','technical_v34_rgbd_stream_right','technical_v34_rgbd_stream_left'):
        records=read(out/'queue'/run/'rgbd_validation_result.json')['records']
        for row in records:
            z=np.load(row['evidence']);joints=dict(zip(z['joint_names'].tolist(),z['joint_pos']))
            mask,removed=filter_mask(z['depth_m'],z['intrinsic'],z['camera_to_robot'],z['mask'].astype(bool),joints)
            edge=extract_edges(z['rgb'],z['depth_m'],z['intrinsic'],z['camera_to_robot'],mask,now=0,stamp=0)
            rows.append(dict(run=run,step=int(z['physics_step']),original_valid=row['valid'],filtered_valid=edge.valid,
                original_reason=row['reason'],filtered_reason=edge.reason,removed_robot_pixels=removed,width_m=edge.width_m,
                left_robot_m=None if edge.left_robot_m is None else edge.left_robot_m.tolist(),
                right_robot_m=None if edge.right_robot_m is None else edge.right_robot_m.tolist(),
                source_sha256=sha(Path(row['evidence']))))
    dest=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/RGBD_SELF_MASK_REPLAY.json'
    write(dest,dict(schema='SIM5090_RECORDED_RGBD_SELF_MASK_REPLAY',source='Actual saved RGB-D/SAM/encoder frames, never new physics or new inference',padding_m=.02,
        uses_world_pose_or_obstacle_truth=False,occluded_edges_not_reconstructed=True,records=rows))
    for name in sorted({r['run'] for r in rows}):
        items=[r for r in rows if r['run']==name];print(name,'before',sum(r['original_valid'] for r in items),'after',sum(r['filtered_valid'] for r in items),'frames',len(items))
if __name__=='__main__':replay()

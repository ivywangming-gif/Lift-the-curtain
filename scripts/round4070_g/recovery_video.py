"""Orthographic replay of real link-frame USD poses and recorded deformable nodes."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import trimesh
from numba import njit
from scipy.spatial.transform import Rotation

from run_sim5090_v1 import read,sha
from audit_sim5090_expa_infrastructure_closure import rot

@njit(cache=True)
def raster(img,depth,verts,faces,color):
    height,width=depth.shape
    for face in faces:
        a,b,c=face
        ax,ay,az=verts[a]
        bx,by,bz=verts[b]
        cx,cy,cz=verts[c]
        l=max(0,int(min(ax,bx,cx)))
        u=min(width-1,int(max(ax,bx,cx)))
        m=max(0,int(min(ay,by,cy)))
        n=min(height-1,int(max(ay,by,cy)))
        if u<l or n<m:continue
        ux,uy,uz=bx-ax,by-ay,bz-az
        vx,vy,vz=cx-ax,cy-ay,cz-az
        nx,ny,nz=uy*vz-uz*vy,uz*vx-ux*vz,ux*vy-uy*vx
        if abs(nz)<1.e-7:continue
        r=(nx*nx+ny*ny+nz*nz)**.5
        light=.48+.45*abs((-.42*nx-.65*ny+.63*nz)/r)+.12*abs(nz/r)
        for y in range(m,n+1):
            for x in range(l,u+1):
                s=((x-ax)*vy-(y-ay)*vx)/nz
                t=(ux*(y-ay)-uy*(x-ax))/nz
                if s<0 or t<0 or s+t>1:continue
                z=az+s*uz+t*vz
                if z<depth[y,x]:continue
                depth[y,x]=z
                for j in range(3):img[y,x,j]=min(255,int(color[j]*light))

def parts(urdf,names):
    meshes=[]
    for link in ET.parse(urdf).findall('link'):
        name=link.get('name')
        if name not in names:continue
        for v in link.findall('visual'):
            mesh=v.find('geometry/mesh')
            if mesh is None:continue
            m=trimesh.load(urdf.parent/mesh.get('filename'),process=True)
            tr=v.find('origin')
            vert=np.array(m.vertices)*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            if tr is not None:
                vert=Rotation.from_euler('xyz',np.fromstring(tr.get('rpy','0 0 0'),sep=' ')).apply(vert)
                vert+=np.fromstring(tr.get('xyz','0 0 0'),sep=' ')
            color=(215,227,235) if 'dark' not in str(getattr(v.find('material'),'attrib',{})) else (87,104,125)
            if 'rubber_hand' in name:color=(71,221,204) if name.startswith('left') else (251,177,88)
            meshes.append((names.index(name),name,vert,np.asarray(m.faces,dtype=np.int32),np.array(color)))
    assert len([x for x in meshes if 'rubber_hand' in x[1]])==2
    return meshes

def label(img,s,x,y,size=.62,color=(213,227,242)):
    cv2.putText(img,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def render(run,output,title):
    a=read(run/'run_config.json')
    names=read(run/'native_body_inventory.json')['body_names']
    urdf=Path(read(a['foundation_bank'])['urdf'])
    meshes=parts(urdf,names)
    d=dict(np.load(run/'standing_trace.npz'))
    front=run/'core_initial_rigid_clearance.json'
    wall=read(front)['actual_front_x_m'] if front.exists() else None
    cloth={}
    if (run/'geometry_audit_states/index.json').exists():
        faces=np.load(run/'recovery_faces.npy').astype(np.int32)
        for f in read(run/'geometry_audit_states/index.json')['chunks']:
            assert sha(f['path'])==f['sha256']
            with np.load(f['path']) as z:
                cloth.update(zip(z['step'].tolist(),z['positions']))
    start=np.flatnonzero(d['phase']=='extend')[0]
    fps=10
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.exists():raise FileExistsError(output)
    enc=imageio_ffmpeg.write_frames(str(output),(1440,864),fps=fps,codec='libx264',quality=8,
                                     output_params=['-threads','3','-movflags','+faststart'])
    enc.send(None)
    steps=[]
    # x,z projected with y as viewing depth. Both closeups retain fixed cameras.
    for i in range(max(0,start-(0 if cloth else 200)),len(d['step']),20):
        step=int(d['step'][i])
        if cloth and step not in cloth:continue
        image=np.full((864,1440,3),(10,19,32),np.uint8)
        rotations=rot(d['body_quat'][i])
        world=[(name,v@rotations[k].T+d['body_pos'][i,k],f,c) for k,name,v,f,c in meshes]
        for j,(x0,y0,w,h,cx,cz,scale) in enumerate([(24,91,685,702,.34,.75,413),
                (728,91,688,343,.575,1.04,968),(728,450,688,343,.575,1.04,968)]):
            panel=np.full((h,w,3),(22,36,52),np.uint8)
            depth=np.full((h,w),-1e6)
            def project(v):
                return np.c_[w*.5+scale*(v[:,0]-cx),h*.5-scale*(v[:,2]-cz),v[:,1]*scale*(1 if j==1 else -1)]
            for x in np.arange(-.5,1.3,.1):
                col=int(w*.5+(x-cx)*scale)
                cv2.line(panel,(col,0),(col,h),(31,47,63),1)
            for z in np.arange(0.,1.7,.1):
                yy=int(h*.5-(z-cz)*scale)
                cv2.line(panel,(0,yy),(w,yy),(37,55,73) if z>.01 else (115,146,162),1)
            if wall is not None:
                x=int(w*.5+(wall-cx)*scale)
                cv2.rectangle(panel,(x,0),(x+int(.04*scale),min(h,int(h*.5+cz*scale))),(94,61,62),-1)
                cv2.line(panel,(x,0),(x,min(h,int(h*.5+cz*scale))),(245,117,99),2)
            if cloth:
                # Side projection of actual nodes as a translucent wire mesh.
                xy=project(cloth[step])[:,:2].astype(np.int32)
                layer=panel.copy()
                cv2.polylines(layer,xy[faces],True,(93,168,245),1)
                cv2.addWeighted(layer,.67,panel,.33,0,panel)
            for name,verts,tri,col in world:
                if j and name.startswith('right' if j==1 else 'left'):continue
                raster(panel,depth,project(verts),tri,col)
            for side in range(2):
                if j and j!=side+1:continue
                xy=project(d['tip'][i])[side,:2]
                cv2.circle(panel,tuple(xy.astype(int)),4,(251,250,254),-1,cv2.LINE_AA)
            label(panel,('FIXED SIDE','LEFT HAND','RIGHT HAND')[j],17,28,.59,((184,205,227),(71,221,204),(251,177,88))[j])
            image[y0:y0+h,x0:x0+w]=panel
        label(image,'G1   /   '+title,26,51,.86)
        label(image,str(d['phase'][i]).upper(),761,51,.74,(96,218,205))
        label(image,'t = %.3f s    #%05d'%(d['time_s'][i],step),1120,51,.68)
        label(image,'NATIVE 200 Hz   /   10 fps replay     Grid 0.10 m     White dots: FK tips',26,836,.58)
        label(image,'Root x %+.3f m    |gyro| %.3f rad/s'%(d['root'][i,0],np.linalg.norm(d['root'][i,10:13])),968,836,.59)
        enc.send(np.ascontiguousarray(image))
        steps.append(step)
    enc.close()
    if not steps or any(b-a!=20 for a,b in zip(steps,steps[1:])):raise ValueError('Noncontiguous replay')
    meta=dict(native_trace_sha256=sha(run/'standing_trace.npz'),output_sha256=sha(output),
              steps=steps,fps=fps,frame_interpolation=False,wall_front_m=wall,
              raw_cloth_nodes=bool(cloth),render='G1 URDF visuals, recorded body poses, orthographic split view')
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('title')
    a=p.parse_args()
    render(a.run,a.output,a.title)

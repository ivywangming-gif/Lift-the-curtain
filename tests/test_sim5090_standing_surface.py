from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from sim5090_standing_surface import visible_plane

def test_visible_plane_recovers_frontal_surface_without_edge_geometry():
    depth=np.full((60,80),1.5);mask=np.ones_like(depth,dtype=bool)
    k=np.array([[100.,0,40],[0,100.,30],[0,0,1.]])
    transform=np.eye(4);transform[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];transform[0,3]=.5
    plane=visible_plane(depth,k,transform,mask)
    assert plane is not None and abs(plane['point'][0]-2.)<1e-6
    assert plane['normal'][0]<-.99

def test_visible_plane_rejects_fragmented_support():
    depth=np.full((60,80),1.5);mask=np.zeros_like(depth,dtype=bool);mask[::2,::2]=True
    k=np.array([[100.,0,40],[0,100.,30],[0,0,1.]])
    assert visible_plane(depth,k,np.eye(4),mask) is None

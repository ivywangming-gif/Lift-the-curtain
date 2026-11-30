from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from sim5090_standing_surface import controlled_initial_clearance, docking_stop_terms, tracked_plane_mask, visible_plane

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


def test_depth_tracker_selects_only_points_near_the_current_plane():
    depth=np.full((60,80),1.5);depth[:, :20]=1.35
    k=np.array([[100.,0,40],[0,100.,30],[0,0,1.]])
    transform=np.eye(4);transform[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];transform[0,3]=.5
    mask=tracked_plane_mask(depth,k,transform,[2.,0.,0.],[-1.,0.,0.])
    assert mask is not None
    assert mask[:,20:].all() and not mask[:,:20].any()


def test_docking_stop_counts_future_terms_and_never_uses_image_wall_age():
    terms=docking_stop_terms(.22,.065,.22,future_control_delay_s=.02,
                             uncertainty_margin_m=.005,target_gap_m=.025)
    assert terms['measured_braking_distance_m']==pytest.approx(.065)
    assert terms['future_control_delay_distance_m']==pytest.approx(.0044)
    assert terms['stop_threshold_m']==pytest.approx(.0994)


def test_depth_tracker_cannot_expand_to_unidentified_coplanar_target():
    depth=np.full((60,80),1.5)
    k=np.array([[100.,0,40],[0,100.,30],[0,0,1.]])
    transform=np.eye(4);transform[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    mask=tracked_plane_mask(depth,k,transform,[1.5,0.,0.],[-1.,0.,0.],
        min_samples=500,region_robot_to_frame=np.eye(4),region_bounds_m=[[1.4,-.15,-.3],[1.6,.15,.3]])
    assert mask is not None and mask.sum()>=500
    assert not mask[:,:29].any() and not mask[:,52:].any()


def test_controlled_initialization_uses_real_board_front_not_cloth_plane():
    source=dict(chosen_stand_off_m=.46,offline_native_envelope_initial_clearance_m={'left_hand':.0156,'right_hand':.0738})
    assert min(controlled_initial_clearance(source,.46,.72).values())==pytest.approx(.0156)
    with pytest.raises(ValueError,match='NOT_CLEAR'):
        controlled_initial_clearance(source,.46,.72,.70)
    assert min(controlled_initial_clearance(source,.49,.72,.70).values())==pytest.approx(.0256)

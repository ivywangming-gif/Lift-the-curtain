"""Robot foreground rejection must preserve obstacle pixels behind the robot."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from sim5090_rgbd_self_mask import EncoderSelfMask

def test_depth_correspondence_distinguishes_robot_from_far_surface():
    model=EncoderSelfMask.__new__(EncoderSelfMask);model.padding=.02
    class FixedEncoder:
        def pose(self,name,joints):
            p=np.eye(4);p[2,3]=1.;return p
    model.kin=FixedEncoder()
    model.parts=[dict(body_name='left_rubber_hand',type='sphere',center_body_m=[0,0,0],radius_m=.1)]
    # Both pixels lie within the projected hand silhouette. Only the1m
    # return belongs to the robot; the2m return must remain visible evidence.
    depth=np.array([[1.,2.]])
    k=np.array([[100.,0.,0.],[0.,100.,0.],[0.,0.,1.]])
    original=np.ones((1,2),bool)
    result,n=model(depth,k,np.eye(4),original,{})
    assert result.tolist()==[[False,True]] and n==1
    assert original.all()  # Recorded SAM masks are never mutated.

def test_detection_filter_rejects_arm_but_keeps_measured_surface():
    model=EncoderSelfMask.__new__(EncoderSelfMask);model.padding=.02
    class Encoder:
        def pose(self,name,joints):return np.eye(4)
    model.kin=Encoder()
    model.parts=[dict(body_name='hand',type='sphere',center_body_m=[0,0,1],radius_m=.3)]
    depth=np.full((100,100),2.);depth[:,:50]=1.
    k=np.array([[1000.,0.,25.],[0.,1000.,50.],[0.,0.,1.]])
    assert not model.visible_box(depth,k,np.eye(4),[0,0,50,100],{})
    assert model.visible_box(depth,k,np.eye(4),[50,0,100,100],{})
    selector=model.box_selector(depth,k,np.eye(4),{},stride=4)
    assert not selector([0,0,50,100])
    assert selector([50,0,100,100])
    depth[:]=np.inf
    assert not model.visible_box(depth,k,np.eye(4),[0,0,100,100],{})

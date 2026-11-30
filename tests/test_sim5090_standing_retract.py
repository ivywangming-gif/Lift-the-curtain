"""A geometric retreat must move the measured tip back, never reload forward."""
import numpy as np
from sim5090_standing_retract import retreat_increment


class LinearArm:
    def pose(self,link,joints):
        t=np.eye(4);t[:3,3]=[joints['x'],joints['y'],joints['z']];return t


def test_retreat_direction_and_joint_offset_bound():
    arm=LinearArm();q=dict(x=.4,y=.2,z=.3)
    delta,point=retreat_increment(arm,'hand',q,list(q),np.zeros(3),np.array([.2,.2,.3]),np.eye(3))
    assert delta[0]<0 and abs(delta[0])<=.04
    assert np.allclose(delta[1:],0)
    assert np.allclose(point,[.4,.2,.3])


def test_reached_goal_does_not_integrate_target_error():
    q=dict(x=.2,y=.2,z=.3)
    delta,_=retreat_increment(LinearArm(),'hand',q,list(q),np.zeros(3),np.array([.2,.2,.3]),np.eye(3))
    assert np.allclose(delta,0)

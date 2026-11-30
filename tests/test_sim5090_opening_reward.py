import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from sim5090_opening_reward import projected_clear_fraction


def test_forward_bulge_does_not_create_an_opening_but_lateral_clearance_does():
    p=np.array([[.7,-.6,0.],[.7,.6,0.],[.7,.6,2.],[.7,-.6,2.]])
    faces=np.array([[0,1,2],[0,2,3]])
    closed=projected_clear_fraction(p,faces,0.,.76)
    p[:,0]+=[0.,.6,.3,.1]
    assert projected_clear_fraction(p,faces,0.,.76)==pytest.approx(closed)
    assert closed==0.
    p[:,1]+=1.2
    assert projected_clear_fraction(p,faces,0.,.76)==1.


def test_triangle_edges_not_node_counts_determine_obstruction():
    p=np.array([[.7,-1.,-.5],[.7,1.,-.5],[.7,0.,2.]])
    # No vertex is inside the corridor but its surface still obstructs it.
    assert projected_clear_fraction(p,np.array([[0,1,2]]),0.,.76)<.2
    with pytest.raises(ValueError):projected_clear_fraction(p,np.array([[0,1,9]]),0.,.76)

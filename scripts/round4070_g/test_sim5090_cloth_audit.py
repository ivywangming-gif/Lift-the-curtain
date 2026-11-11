import unittest

import numpy as np

from audit_sim5090_cloth import relation_at_tolerance, world_aabb
from collision_geometry import prepare_convex


class EnvelopePenetrationTests(unittest.TestCase):
    def setUp(self):
        self.box = prepare_convex(np.c_[np.r_[np.eye(3),-np.eye(3)],np.full(6,-.05)])

    def test_contact_with_outer_envelope_does_not_imply_deep_penetration(self):
        triangle = np.array([[.048,-.01,-.01],[.048,.01,-.01],[.048,0.,.01]])
        status, relation = relation_at_tolerance(triangle,self.box,False)
        self.assertTrue(relation['intersects_closed'])
        self.assertEqual(status,'EXCLUDES_PENETRATION_BEYOND_TOLERANCE')

    def test_inner_overlap_is_unknown_for_envelope_and_invalid_only_for_exact(self):
        triangle = np.array([[.040,-.01,-.01],[.040,.01,-.01],[.040,0.,.01]])
        self.assertEqual(relation_at_tolerance(triangle,self.box,False)[0],
                         'OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN')
        self.assertEqual(relation_at_tolerance(triangle,self.box,True)[0],'ACTUAL_PENETRATION')

    def test_crossing_triangle_detected_when_all_vertices_are_outside(self):
        triangle = np.array([[0.,-.1,-.1],[0.,.1,-.1],[0.,0.,.1]])
        self.assertEqual(relation_at_tolerance(triangle,self.box,False)[0],
                         'OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN')

    def test_rotated_off_center_bounds_enclose_every_corner(self):
        low,high = np.array([-.1,-.2,.03]),np.array([.2,.1,.12])
        a=.71
        rotation=np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
        position=np.array([.6,-.3,.7])
        lo,hi=world_aabb((low,high),rotation,position)
        corners=np.array([[high[j] if i&(1<<j) else low[j] for j in range(3)] for i in range(8)])
        actual=corners@rotation.T+position
        np.testing.assert_allclose(lo,actual.min(0),atol=1e-12)
        np.testing.assert_allclose(hi,actual.max(0),atol=1e-12)


if __name__ == '__main__':
    unittest.main()

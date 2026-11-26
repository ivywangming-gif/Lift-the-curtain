"""Safety regression: a triangle can penetrate even with all nodes outside."""
from collections import Counter

import numpy as np
import pytest

from collision_geometry import prepare_convex
from sim5090_v4_cloth_guard import NativeClothGuard


def guard(exact=True):
    result = NativeClothGuard.__new__(NativeClothGuard)
    normals = np.r_[np.eye(3), -np.eye(3)]
    vertices = np.array([[x, y, z] for x in (-.01, .01) for y in (-.01, .01) for z in (-.01, .01)])
    geometry = prepare_convex(np.c_[normals, np.full(6, -.01)], vertices=vertices)
    result.parts = [(dict(body_index=0, body_name='fixture', exact_intersection_allowed=exact), geometry)]
    result.faces = np.array([[0, 1, 2]])
    result.node_count = 3
    result.rows, result.counts = [], Counter()
    return result


@pytest.mark.parametrize('x', [.03, .01])
def test_separation_and_surface_contact_do_not_trigger_deep_penetration(x):
    triangle = np.array([[x, -.1, -.1], [x, .1, -.1], [x, 0., .1]])
    assert guard().check(1, triangle, np.zeros((1, 3)), np.array([[1., 0., 0., 0.]])) is None


@pytest.mark.parametrize('exact,status', [(True, 'ACTUAL_PENETRATION'),
                                         (False, 'OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN')])
def test_interior_crossing_stops_without_mislabeling_conservative_geometry(exact, status):
    triangle = np.array([[0., -.1, -.1], [0., .1, -.1], [0., 0., .1]])
    assert np.all(np.max(np.abs(triangle), axis=1) > .01)
    result = guard(exact).check(1, triangle, np.zeros((1, 3)), np.array([[1., 0., 0., 0.]]))
    assert result['status'] == status

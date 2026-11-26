"""Online native-body / recorded-surface safety for V4 software diagnostics.

Uses the already verified host collision library. Conservative overlaps stop the
run as unverified; they are never relabeled as actual penetration or BLOCKED.
No values from this module are model inputs or passage labels.
"""
from collections import Counter

import numpy as np

from audit_sim5090_cloth import bind_library, prepared_parts, relation_at_tolerance, world_aabb
from collision_clearance import _rotations
from run_sim5090_v1 import ROOT, sha


class NativeClothGuard:
    def __init__(self, run, bundle):
        from pxr import Usd, UsdGeom
        library_path = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
        library = bind_library(run, library_path)
        self.library_sha256 = sha(library_path)
        self.parts = prepared_parts(library)
        stage = Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
        faces, offset = [], 0
        for info in bundle.infos:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info.prim_path))
            if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
                raise ValueError('Native cloth guard requires the actual triangular topology')
            faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)+offset).tolist())
            offset += len(info.rest_points)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.node_count = offset
        self.counts = Counter()
        self.rows = []
        self.hand_indices = [library['body_names'].index(side+'_rubber_hand') for side in ('left', 'right')]

    def check(self, step, nodes, body_positions, body_quaternions):
        if nodes.shape != (self.node_count, 3):
            raise ValueError('Native cloth node count differs from saved USD')
        rotations, _ = _rotations(body_quaternions, 1e-4)
        cloth_low, cloth_high = nodes.min(0), nodes.max(0)
        tested = 0
        for part, geometry in self.parts:
            body = part['body_index']
            low, high = world_aabb(geometry['aabb'], rotations[body], body_positions[body])
            if np.any(cloth_high < low) or np.any(cloth_low > high):
                continue
            triangles = ((nodes-body_positions[body]) @ rotations[body])[self.faces]
            bounds = geometry['aabb']
            ids = np.flatnonzero(np.all(triangles.max(1) >= bounds[0], axis=1)
                & np.all(triangles.min(1) <= bounds[1], axis=1))
            if geometry['type'] == 'convex' and len(ids):
                planes = geometry['planes']
                signed = np.einsum('tvk,pk->tvp', triangles[ids], planes[:, :3])+planes[:, 3]
                ids = ids[np.all(signed.min(1) < -.005-1e-9, axis=1)]
            for face in ids:
                status, relation = relation_at_tolerance(triangles[face], geometry,
                                                       part['exact_intersection_allowed'])
                tested += 1
                self.counts[status] += 1
                if status != 'EXCLUDES_PENETRATION_BEYOND_TOLERANCE':
                    row = dict(step=int(step), body=part['body_name'], face=int(face), status=status,
                               inner_witness_clearance_m=relation['inner_witness_clearance_m'])
                    self.rows.append(row)
                    return row
        self.counts['checked_samples'] += 1
        self.counts['narrow_phase_tests'] += tested
        return None

    def report(self):
        return dict(schema='SIM5090_V4_ONLINE_NATIVE_CLOTH_GUARD_V1',
                    library_sha256=self.library_sha256, strict_tolerance_m=.005,
                    counts=dict(self.counts), failures=self.rows,
                    scope='Sampled safety check, not continuous-time certification or a traversability label')

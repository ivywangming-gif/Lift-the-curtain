"""Check actual recorded cloth triangles against the native fixed wall."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write
from physics_wall_evidence import validate_wall_snapshot
from collision_geometry import prepare_convex, triangle_collider_relation


def audit(run):
    from pxr import Usd, UsdGeom
    wall_path = run/'g_wall_collision_evidence.json'
    evidence = read(wall_path)
    wall = validate_wall_snapshot(evidence, evidence['expected_wall_evaluation_only'])
    if not wall:
        raise ValueError('An actual verified fixed wall is required')
    archive = run/'source_snapshot/physics_wall_evidence_bimanual.py'
    if sha(archive)!=evidence['source_sha256']:
        raise ValueError('Native wall evidence source changed')
    center, size = np.array(wall['center_xyz']), np.array(wall['size_xyz'])
    low, high = center-size/2, center+size/2
    normals = np.vstack((np.eye(3), -np.eye(3)))
    planes = np.c_[normals, np.r_[-high, low]]
    vertices = np.array([[high[j] if i & (1 << j) else low[j] for j in range(3)] for i in range(8)])
    geometry = prepare_convex(planes, vertices=vertices)
    stage = Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
    binding = json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
    faces, offset = [], 0
    for info in binding['infos']:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']))
        if not np.all(np.array(mesh.GetFaceVertexCountsAttr().Get())==3):
            raise ValueError('Actual native cloth topology must be triangular')
        faces.extend((np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+offset).tolist())
        offset += len(info['rest_points'])
    faces = np.array(faces, int)
    sources = [wall_path, archive, run/'g1_safety_scene.usd']
    phases, witnesses = [], []
    for name in ('synchronized_cloth_diagnostic.npz', 'followup_synchronized_cloth.npz'):
        path = run/name
        sources.append(path)
        with np.load(path, allow_pickle=False) as raw:
            steps, points = raw['step'], raw['positions']
        if (len(steps)<2 or not np.all(np.diff(steps)==1) or points.shape!=(len(steps),offset,3)
                or not np.isfinite(points).all()):
            raise ValueError('Complete finite 200Hz cloth states required')
        tested = 0
        for step, positions in zip(steps, points):
            triangles = positions[faces]
            possible = np.all(triangles.max(1)>low+.005,axis=1)&np.all(triangles.min(1)<high-.005,axis=1)
            for index in np.flatnonzero(possible):
                relation = triangle_collider_relation(triangles[index], geometry, penetration_tolerance=.005)
                tested += 1
                if relation['inner_penetration']:
                    witnesses.append(dict(source=name, step=int(step), triangle_index=int(index),
                        inner_clearance_m=relation['inner_witness_clearance_m']))
                    break
            if witnesses:
                break
        phases.append(dict(source=name, samples=len(steps), narrow_phase_tests=tested))
        if witnesses:
            break
    return dict(schema='round4070-g.sim5090.static-wall-cloth.v1',
        status='PHYSICS_INVALID' if witnesses else 'DISCRETE_200HZ_5MM_CLEAR',
        phases=phases, witnesses=witnesses, wall=wall,
        source_hashes={p.relative_to(run).as_posix():sha(p) for p in sources},
        auditor_sha256=sha(__file__),
        scope='Actual triangular surfaces versus independently verified native static Cube; '
            '200Hz recorded states, 5mm tolerance; no continuous-time or contact-force claim.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args = parser.parse_args()
    target = args.run/'static_wall_cloth_audit_v1.json'
    if target.exists():
        raise FileExistsError('Never replace a static wall/cloth audit')
    archive = args.run/'audit_sources'/(sha(__file__)+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__, archive)
    result = audit(args.run.resolve())
    write(target,result)
    print(result['status'],result['phases'],result['witnesses'])


if __name__=='__main__':
    main()

"""Read-only, versioned cloth-face/hand-AABB proximity proxy.

This corrects sparse node sampling, not a physical guard or a contact
certificate. A feasible point on a recorded triangle must lie within the
unchanged 5mm Euclidean distance of the same-step native hand local AABB.
The native hand envelope remains conservative. No online/model inputs change.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from audit_sim5090_cloth import bind_library, prepared_parts
from collision_clearance import _rotations
from run_sim5090_v1 import ROOT, read, sha, write

REVISION = 'EXPA_CLOTH_FACE_PROXIMITY_V1'
TOLERANCE_M = .005


def triangle_box_witness(triangle, low, high, tolerance=TOLERANCE_M):
    """Return a feasible near point; optimizer success alone is never evidence."""
    triangle = np.asarray(triangle, dtype=float)
    low, high = np.asarray(low), np.asarray(high)
    if (triangle.shape != (3, 3) or not np.isfinite(triangle).all()
            or np.any(high <= low)):
        raise ValueError('INVALID_TRIANGLE_OR_BOX')
    def point(weights):
        return triangle[0] + weights @ (triangle[1:] - triangle[0])
    def objective(weights):
        p = point(weights)
        return float(np.square(p - np.clip(p, low, high)).sum())
    fit = minimize(objective, [1/3, 1/3], method='SLSQP', bounds=[(0, 1)] * 2,
                   constraints=[dict(type='ineq', fun=lambda w: 1-w.sum())],
                   options=dict(ftol=1e-14, maxiter=80))
    # Project to an explicitly feasible barycentric combination before
    # evaluating its distance. A local/nonoptimal point can only miss a
    # proximity, never invent one. No L-infinity expansion replaces Euclidean.
    weights = np.r_[1-float(np.sum(fit.x)), fit.x]
    if not np.isfinite(weights).all():
        return None
    weights = np.maximum(weights, 0); weights /= weights.sum()
    p = weights @ triangle
    gap = float(np.linalg.norm(p - np.clip(p, low, high)))
    if gap > tolerance:
        return None
    return dict(barycentric_weights=weights.tolist(), triangle_point_local_m=p.tolist(),
                euclidean_point_to_native_local_aabb_m=gap)


def audit(run, history, output_root):
    from pxr import Usd, UsdGeom
    run, output_root = Path(run), Path(output_root)
    names = ('g1_safety_scene.usd', 'standing_trace.npz', 'cloth_states.npz',
             'native_body_inventory.json', 'asset_evidence.json')
    sources = {n: sha(run/n) for n in names}
    library_path = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
    with np.load(ROOT/history['observations_path'], allow_pickle=False) as h:
        start = float(h['timestamps'][0])
    end = float(history['cutoff_step']) * .005
    identity = dict(revision=REVISION, source_sha256=sha(__file__), sources=sources,
                    library_sha256=sha(library_path), probe_window_s=[start, end])
    import hashlib
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = output_root/(run.name+'_'+key[:16]+'.json')
    if target.exists():
        result = read(target)
        if result['identity'] != identity:
            raise ValueError('FACE_PROXIMITY_CACHE_IDENTITY_MISMATCH')
        return result
    library = bind_library(run, library_path)
    parts = [(p, g) for p, g in prepared_parts(library) if p['body_name'] in
             ('left_rubber_hand', 'right_rubber_hand')]
    if len(parts) != 2:
        raise ValueError('MISSING_TWO_NATIVE_HANDS')
    stage = Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
    binding = json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
    faces, offset = [], 0
    for info in binding['infos']:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']))
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError('NONTRIANGULAR_ACTUAL_CLOTH')
        faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+offset).tolist())
        offset += len(info['rest_points'])
    faces = np.asarray(faces)
    with np.load(run/'standing_trace.npz', allow_pickle=False) as z:
        robot = {k:z[k] for k in ('step','time_s','body_pos','body_quat')}
    witnesses = []; checked = 0
    with np.load(run/'cloth_states.npz', allow_pickle=False) as cloth:
        for j in np.flatnonzero((cloth['time'] >= start) & (cloth['time'] <= end)):
            step = int(cloth['step'][j]); i = int(np.searchsorted(robot['step'],step))
            if (i >= len(robot['step']) or robot['step'][i] != step or
                    abs(float(robot['time_s'][i]-cloth['time'][j])) > 1e-7):
                raise ValueError('CLOTH_ROBOT_NONIDENTICAL_PHYSICS_CLOCK')
            rotations, _ = _rotations(robot['body_quat'][i], 1e-4)
            checked += 1
            for part, geometry in parts:
                body = part['body_index']
                local = (cloth['positions'][j]-robot['body_pos'][i,body]) @ rotations[body]
                triangles = local[faces]; low, high = geometry['aabb']
                gap = np.maximum(np.maximum(low-triangles.max(1),triangles.min(1)-high),0)
                candidates = np.flatnonzero(np.linalg.norm(gap,axis=1) <= TOLERANCE_M)
                for face in candidates:
                    witness = triangle_box_witness(triangles[face],low,high)
                    if witness is not None:
                        witnesses.append(dict(step=step,time_s=float(cloth['time'][j]),
                            body=part['body_name'],face=int(face),
                            native_geometry_mode=part['evidence_mode'],**witness))
                        break
    result = dict(identity=identity, valid_proximity_proxy=bool(witnesses),
                  tolerance_m=TOLERANCE_M, sampled_hz=10, checked_same_step_samples=checked,
                  direct_contact_certified=False, native_envelope_conservative=True,
                  physics_guards_or_motion_changed=False, first_near_proxy_s=min(
                      (w['time_s'] for w in witnesses), default=None), witnesses=witnesses,
                  meaning='Feasible actual cloth-face point near same-step hand AABB; not a native contact or rigid wall contact certificate',
                  artifact=str(target))
    write(target,result)
    return result


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--history',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    a=p.parse_args();r=audit(a.run,read(a.history),a.output_root)
    print(json.dumps({k:v for k,v in r.items() if k not in ('identity','witnesses')}))

"""Audit recorded cloth against this host's actual native robot geometry.

For A contained in an outer envelope B, erosion(A, d) is contained in
erosion(B, d). Separation from the eroded envelope therefore rules out
penetration deeper than d. Envelope overlap cannot certify penetration.
This new diagnostic does not change the frozen V5/V6 auditors or labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write
from collision_clearance import _rotations
from collision_geometry import prepare_convex, prepare_sphere, prepare_cylinder, triangle_collider_relation


def bind_library(run, path):
    library = read(path)
    if library.get('status') != 'VERIFIED_MIXED_EXACT_AND_CONSERVATIVE':
        raise ValueError('Native library/frame validation not complete')
    for name, digest in library['source_files'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('Native calibration source changed: '+name)
    if sha(library['runtime_physx_binding']['module_path']) != library['runtime_physx_binding']['module_sha256']:
        raise ValueError('Native PhysX binary changed since calibration')
    actual = read(run/'asset_evidence.json')
    for name, digest in library['source_asset_layers'].items():
        if sha(name) != digest or actual['layer_hashes'].get(name) != digest:
            raise ValueError('Actual robot layer differs: '+name)
    inventory = read(run/'native_body_inventory.json')
    if (inventory['status'] != 'CAPTURED' or inventory['body_names'] != library['body_names']
            or inventory['shape_count'] != library['native_collision_shape_count']
            or inventory['source_sha256'] != library['verifier_source_sha256']):
        raise ValueError('Actual native inventory/source mismatch')
    bodies = {b['body_name']:b for b in inventory['bodies']}
    for old in library['native_query_template']:
        now = bodies[old['body_name']]
        if not now['finished'] or now['body_path'] != old['body_path'] or len(now['colliders']) != len(old['colliders']):
            raise ValueError('Actual native body/shape mismatch')
        if not now['rigid_body_results'] or any(x != 'PhysxPropertyQueryResult.VALID' for x in now['rigid_body_results']):
            raise ValueError('Invalid native rigid body query')
        for a,b in zip(old['colliders'], now['colliders']):
            if a['path'] != b['path'] or a['ordinal'] != b['ordinal'] or b['result'] != 'PhysxPropertyQueryResult.VALID':
                raise ValueError('Native collider identity mismatch')
            for key in ('aabb_local_min','aabb_local_max','local_pos','local_rot_xyzw'):
                if not np.allclose(a[key],b[key],rtol=0,atol=1e-6):
                    raise ValueError('Native collider fingerprint changed: '+key)
            if not np.isclose(a['volume'],b['volume'],rtol=1e-6,atol=1e-10):
                raise ValueError('Native collider volume changed')
    return library


def prepared_parts(library):
    parts = []
    for part in library['parts']:
        if part['type'] == 'convex':
            geometry = prepare_convex(part['planes_body_m'],vertices=part['vertices_body_m'])
        elif part['type'] == 'sphere':
            geometry = prepare_sphere(part['radius_m'],center=part['center_body_m'])
        elif part['type'] == 'cylinder':
            geometry = prepare_cylinder(part['radius_m'],part['half_height_m'],axis=part['axis_body'],center=part['center_body_m'])
        else:
            raise ValueError('Unsupported actual native shape')
        parts.append((part,geometry))
    return parts


def relation_at_tolerance(triangle, geometry, exact, tolerance=.005):
    relation = triangle_collider_relation(triangle,geometry,penetration_tolerance=tolerance)
    if not relation['inner_penetration']:
        status = 'EXCLUDES_PENETRATION_BEYOND_TOLERANCE'
    else:
        status = 'ACTUAL_PENETRATION' if exact else 'OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN'
    return status, relation


def world_aabb(bounds, rotation, position):
    low,high = np.asarray(bounds)
    center = rotation@((low+high)/2)+position
    half = abs(rotation)@((high-low)/2)
    return center-half,center+half


def audit(run, library_path, followup=False, terminal_reference=None):
    from pxr import Usd, UsdGeom
    auditor_digest = sha(__file__)
    archive = run/'audit_sources'/(auditor_digest+'.py')
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        shutil.copyfile(__file__,archive)
    library = bind_library(run, library_path)
    stage = Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
    binding = json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
    faces, offset = [], 0
    for info in binding['infos']:
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(info['prim_path']))
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if not np.all(counts == 3):
            raise ValueError('Actual cloth topology is not triangular')
        faces.extend((np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)+offset).tolist())
        offset += len(info['rest_points'])
    faces = np.asarray(faces,dtype=np.int64)
    robot_name = 'followup_synchronized_bilateral.npz' if followup else 'synchronized_bilateral_diagnostic.npz'
    cloth_name = 'followup_synchronized_cloth.npz' if followup else 'synchronized_cloth_diagnostic.npz'
    with np.load(run/robot_name,allow_pickle=False) as raw:
        robot = {k:raw[k] for k in ('step','body_pos','body_quat','physics_time_s')}
    with np.load(run/cloth_name,allow_pickle=False) as raw:
        cloth = {k:raw[k] for k in ('step','positions')}
    steps = cloth['step']
    terminal_source = None
    if not followup and steps[-1] == robot['step'][-1]+1:
        if terminal_reference is not None and Path(terminal_reference).name!=terminal_reference:
            raise ValueError('Terminal reference must be an explicitly recorded local basename')
        terminal_source = run/(terminal_reference or 'followup_synchronized_bilateral.npz')
        with np.load(terminal_source,allow_pickle=False) as raw:
            if abs(float(raw['physics_time_s'][0]-robot['physics_time_s'][-1])-.005)>1e-7:
                raise ValueError('Unpaired terminal cloth state has no same-clock body evidence')
            for key in ('body_pos','body_quat','physics_time_s'):
                robot[key] = np.concatenate((robot[key],raw[key][:1]),axis=0)
            robot['step'] = np.r_[robot['step'],steps[-1]]
    if (len(steps)<2 or not np.isin(np.diff(steps),(1,4)).all()
            or robot['body_pos'].shape[1] != len(library['body_names'])
            or cloth['positions'].shape != (len(steps),offset,3)):
        raise ValueError('Synchronized actual body/cloth coverage mismatch')
    events=json.loads((run/'summary.json').read_text()).get('motion_phase_events',[])
    boundary=next((e['control_step'] for e in events if e['phase']=='STABILIZE'),None)
    if boundary is None or not np.all(np.diff(steps)[steps[:-1]>=boundary]==1):
        raise ValueError('V5 interaction requires every native 200 Hz cloth tick')
    indices = np.searchsorted(robot['step'],steps)
    if np.any(indices>=len(robot['step'])) or not np.array_equal(robot['step'][indices],steps):
        raise ValueError('Cloth sample has no same-tick robot sample')
    if not all(np.isfinite(a).all() for a in (robot['body_pos'],robot['body_quat'],cloth['positions'])):
        raise ValueError('Nonfinite recorded state')
    parts = prepared_parts(library)
    counts, by_body, witnesses = Counter(), Counter(), []
    narrow = 0
    world_rejections = 0
    for sample, index in enumerate(indices):
        if sample % 200 == 0:
            print('CLOTH_AUDIT',sample,'/',len(indices),'narrow',narrow,'counts',dict(counts),flush=True)
        rotations,_ = _rotations(robot['body_quat'][index],1e-4)
        cloth_low,cloth_high = cloth['positions'][sample].min(0),cloth['positions'][sample].max(0)
        for part,geometry in parts:
            body = part['body_index']
            world_low,world_high = world_aabb(geometry['aabb'],rotations[body],robot['body_pos'][index,body])
            if np.any(cloth_high<world_low-1e-8) or np.any(cloth_low>world_high+1e-8):
                world_rejections += 1
                continue
            local = (cloth['positions'][sample]-robot['body_pos'][index,body]) @ rotations[body]
            triangles = local[faces]
            bounds = geometry['aabb']
            candidates = np.flatnonzero(np.all(triangles.max(1)>=bounds[0],axis=1)&np.all(triangles.min(1)<=bounds[1],axis=1))
            if geometry['type'] == 'convex' and len(candidates):
                planes = geometry['planes']
                distances = np.einsum('tvk,pk->tvp',triangles[candidates],planes[:,:3])+planes[:,3]
                possible = np.all(distances.min(1)<-.005-1e-9,axis=1)
                counts['EXCLUDES_PENETRATION_BEYOND_TOLERANCE'] += int((~possible).sum())
                candidates = candidates[possible]
            for face in candidates:
                status,relation = relation_at_tolerance(triangles[face],geometry,part['exact_intersection_allowed'])
                narrow += 1
                counts[status] += 1
                if status != 'EXCLUDES_PENETRATION_BEYOND_TOLERANCE':
                    by_body[part['body_name']] += 1
                    if len(witnesses)<30:
                        witnesses.append(dict(step=int(steps[sample]),body_name=part['body_name'],face_index=int(face),
                            status=status,envelope_or_exact_inner_clearance_m=relation['inner_witness_clearance_m']))
    valid = not counts['ACTUAL_PENETRATION'] and not counts['OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN']
    sources = [run/'g1_safety_scene.usd',run/'asset_evidence.json',run/'native_body_inventory.json',run/robot_name,run/cloth_name]
    if terminal_source:
        sources.append(terminal_source)
    return dict(schema='round4070-g.sim5090.v5.discrete-cloth-penetration.v3',
        status='DISCRETE_MIXED_50_200HZ_5MM_CLEAR' if valid else 'PHYSICS_INVALID' if counts['ACTUAL_PENETRATION'] else 'NOT_VERIFIED',
        complete_recorded_body_coverage=True,body_count=len(library['body_names']),shape_count=len(parts),
        sample_count=len(steps),maximum_sample_gap_s=float(np.diff(steps).max()*.005),
        interaction_sample_hz=200,approach_sample_hz=50,mixed_clock_exact_pairing=True,
        strict_penetration_tolerance_m=.005,narrow_phase_tests=narrow,counts=dict(counts),
        conservative_world_aabb_rejections=world_rejections,
        unresolved_or_invalid_by_body=dict(by_body),witnesses=witnesses,
        source_hashes={p.name:sha(p) for p in sources},
        terminal_body_evidence='Actual first follow-up body state at the identical physics clock; no interpolation' if terminal_source else None,
        terminal_reference_file=terminal_source.name if terminal_source else None,
        native_library_path=str(library_path.relative_to(ROOT)),native_library_sha256=sha(library_path),
        auditor_sha256=auditor_digest,auditor_archive=str(archive.relative_to(ROOT)),formal_learning_admitted=False,
        scope='Recorded discrete states only; no internal PhysX RNG or continuous-time guarantee. '
              'Outer-envelope erosion can exclude >5mm penetration but cannot certify contact or actual penetration. '
              'Independent executed follow-up labels remain necessary; frozen V5/V6 statuses unchanged.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--library',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--followup',action='store_true')
    parser.add_argument('--terminal-reference')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Append-only audit output already exists')
    result = audit(Path(args.run).resolve(),Path(args.library).resolve(),followup=args.followup,
        terminal_reference=args.terminal_reference)
    write(output,result)
    print(json.dumps({k:result[k] for k in ('status','sample_count','counts','unresolved_or_invalid_by_body')}))


if __name__ == '__main__':
    main()

"""Read back closed native stages without changing physics or archived assets."""
import argparse
from pathlib import Path

from pxr import Usd,UsdGeom,UsdPhysics

from run_sim5090_v1 import ROOT,read,sha,write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'


def inspect(run):
    fixture = read(run/'recovery_fixture_v1.json')
    path = run/'g1_safety_scene.usd'
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError('Native stage cannot reopen')
    meshes,attachments = [],[]
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/World/Bimanual') and prim.GetTypeName()=='Mesh':
            binding = prim.GetRelationship('material:binding:physics').GetTargets()
            if not binding:
                continue
            material = stage.GetPrimAtPath(binding[0])
            actual = float(material.GetAttribute('omniphysics:density').Get())
            expected = fixture['fixture']['physics']['density_kg_m3']
            if abs(actual-expected)>1e-4:
                raise ValueError('Native density differs from requested physical fixture')
            meshes.append(dict(mesh_path=str(prim.GetPath()),material_path=str(binding[0]),
                actual_density_kg_m3=actual,requested_density_kg_m3=expected,
                vertices=len(UsdGeom.Mesh(prim).GetPointsAttr().Get())))
        if 'Attachment' in prim.GetTypeName():
            indices = prim.GetAttribute('omniphysics:vtxIndicesSrc0').Get()
            enabled = prim.GetAttribute('omniphysics:attachmentEnabled').Get()
            if not enabled or indices is None or not len(indices) or min(indices)<0:
                raise ValueError('Missing or disabled native attachment')
            attachments.append(dict(path=str(prim.GetPath()),enabled=bool(enabled),
                vertex_indices=list(indices)))
    bodies = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
        and str(p.GetPath()).startswith('/World/envs/env_0/Robot')]
    rigid = fixture['fixture']['kind']=='finite_rigid'
    wall_bounds = None
    if rigid:
        wall = stage.GetPrimAtPath('/World/Bimanual/RigidBarrier')
        if not wall:
            raise ValueError('Native rigid barrier missing')
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_]).ComputeWorldBound(wall).ComputeAlignedRange()
        low,high = list(bounds.GetMin()),list(bounds.GetMax())
        p = fixture['fixture']
        center_y = (1 if p['side']=='left' else -1)*(.08+p['width_m']/2)
        expected_low = [float(p['plane']),center_y-p['width_m']/2,0.]
        expected_high = [float(p['plane'])+p['thickness_m'],center_y+p['width_m']/2,p['height_m']]
        if max(abs(a-b) for a,b in zip(low+high,expected_low+expected_high))>1e-5:
            raise ValueError('Actual native finite rigid bounds differ')
        wall_bounds = dict(low=low,high=high,expected_low=expected_low,expected_high=expected_high)
    if (not rigid and (not meshes or not attachments)) or len(bodies)!=39:
        raise ValueError('Native material, attachment or robot body inventory missing')
    return dict(run_id=run.name,usd_sha256=sha(path),fixture_sha256=sha(run/'recovery_fixture_v1.json'),
        status='NATIVE_ATTRIBUTES_READ_BACK',materials=meshes,attachments=attachments,robot_bodies=len(bodies),
        finite_rigid_bounds=wall_bounds,
        actual_physics_label=read(run/'episode_labels_paired_v1.json')['labels']
            if (run/'episode_labels_paired_v1.json').exists() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Use a basename')
    target = OUT/(args.name+'.json')
    if target.exists():
        raise FileExistsError('Append-only readback evidence')
    runs = [inspect(p.parent) for p in sorted((OUT/'g1').glob('*/recovery_fixture_v1.json'))
        if (p.parent/'child_exit.json').exists() and (p.parent/'g1_safety_scene.usd').exists()]
    write(target,dict(source_sha256=sha(__file__),runs=runs,runs_reopened=len(runs),
        scope='CPU USD attribute readback, not a physics acceptance or portable full asset reconstruction. '
            'CPU resolver may not resolve remote Ground or three pre-existing sensor visual references. '
            'Actual physics labels and all failed branches remain unchanged.'))
    print('NATIVE_RECOVERY_READBACK',len(runs),str(target),flush=True)


if __name__=='__main__':
    main()

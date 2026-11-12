"""Reopen canonical DR stages and compare actual material/binding attributes."""
import argparse
import json
from pathlib import Path

import numpy as np

from run_sim5090_v1 import ROOT, read, sha, write

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2'


def verify(path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    path = path.resolve()
    root = path.parent
    stage_path = root/'g1_safety_scene.usd'
    stage = Usd.Stage.Open(str(stage_path))
    if not stage:
        raise ValueError('Cannot reopen canonical stage: '+str(stage_path))
    spec = read(root/'effective_scene.json')['asset']['scene_config']
    binding = json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey('round4070BundleMetadataJson'))
    if binding['scene_id']!=spec['scene_id'] or binding['physical_config_id']!=spec['physical_config_id']:
        raise ValueError('Actual scene binding differs from effective scene')
    attr_names = dict(density_kg_m3='density',dynamic_friction='dynamicFriction',
        static_friction='staticFriction',bend_stiffness='surfaceBendStiffness',
        stretch_stiffness='surfaceStretchStiffness',shear_stiffness='surfaceShearStiffness',
        thickness_m='surfaceThickness')
    surfaces = []
    for info in binding['infos']:
        mesh = stage.GetPrimAtPath(info['prim_path'])
        material,_ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial('physics')
        if not mesh.IsA(UsdGeom.Mesh) or not material:
            raise ValueError('Actual mesh or bound physics material missing')
        actual = {key:material.GetPrim().GetAttribute('omniphysics:'+name).Get()
            for key,name in attr_names.items()}
        actual['damping'] = mesh.GetAttribute('omniphysics:vertexVelocityDamping').Get()
        for key,value in actual.items():
            if value is None or not np.isclose(value,spec['physics'][key],rtol=1e-6,atol=1e-8):
                raise ValueError('Material parameter mismatch: '+str((root.name,key,value,spec['physics'][key])))
        surfaces.append(dict(mesh_path=info['prim_path'],material_path=str(material.GetPath()),actual_physics=actual))
    for constraint in binding['constraints']:
        attachment = stage.GetPrimAtPath(constraint['attachment_path'])
        if not attachment:
            raise ValueError('Missing actual attachment')
        indices = set()
        for prim in Usd.PrimRange(attachment):
            attr = prim.GetAttribute('omniphysics:vtxIndicesSrc0')
            if attr:
                indices.update(map(int,attr.Get() or []))
        if indices!=set(constraint['local_vertex_indices']):
            raise ValueError('Actual attachment indices differ from serialized binding')
    inventory = read(root/'native_body_inventory.json')
    if inventory['body_count']!=39 or not all(stage.GetPrimAtPath(b['body_path']) for b in inventory['bodies']):
        raise ValueError('Reopened robot body inventory differs')
    if not any(prim.IsA(UsdPhysics.Scene) for prim in stage.Traverse()):
        raise ValueError('Native physics scene missing')
    return dict(run_id=root.name,status='NATIVE_REOPEN_ATTRIBUTES_MATCH',
        usd_path=str(stage_path.relative_to(ROOT)),usd_sha256=sha(stage_path),
        parameter_record_sha256=sha(path),surface_materials=surfaces,
        constraints_verified=len(binding['constraints']),robot_bodies_verified=inventory['body_count'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    args = parser.parse_args()
    if Path(args.name).name!=args.name:
        raise ValueError('Use a safe output basename')
    output = OUT/(args.name+'.json')
    if output.exists():
        raise FileExistsError('Reopen evidence is append-only')
    rows = [verify(p) for p in sorted((OUT/'g1').glob('*/parameter_dr_v*.json'))
        if (p.parent/'summary.json').exists()]
    result = dict(source_sha256=sha(__file__),runs=rows,runs_verified=len(rows),
        scope='Canonical USD reopened without Kit stepping; actual material binding, parameters, '
            'attachment indices, robot bodies and physics scene verified. This is not a dynamics validity claim. '
            'The standalone CPU USD resolver cannot compose the remote Ground reference or three sensor visual '
            'references. Ground composition and fully portable scene reconstruction are not verified here; '
            'actual Kit/PhysX and replay evidence remain separate. The legacy mesh material relationship resolves '
            'despite a missing applied MaterialBindingAPI schema warning; no archived USD is rewritten.')
    write(output,result)
    print('NATIVE_PARAMETER_REOPENS',len(rows),'output',output)


if __name__=='__main__':
    main()

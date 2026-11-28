"""Typed readback of saved Native assets; construction is not physics validity.

V2 recording/action/limits stay unchanged. V4 checks sheet overrides individually
and treats rigid and empty controls explicitly rather than requiring cloth.
"""
import json
import numpy as np
from run_sim5090_v1 import sha


def verify(stage, asset, config_path, usd_path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from physics_scene_builder import expanded_sheets
    spec = asset['scene_config']
    binding = json.loads(stage.GetPrimAtPath('/World/Bimanual').GetCustomDataByKey(
        'round4070BundleMetadataJson'))
    surfaces = []
    expected_sheets = expanded_sheets(spec)
    names = dict(density_kg_m3='density', dynamic_friction='dynamicFriction',
        static_friction='staticFriction', bend_stiffness='surfaceBendStiffness',
        stretch_stiffness='surfaceStretchStiffness', shear_stiffness='surfaceShearStiffness',
        thickness_m='surfaceThickness')
    for info, sheet in zip(binding['infos'], expected_sheets):
        mesh = stage.GetPrimAtPath(info['prim_path'])
        material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial('physics')
        if not mesh.IsA(UsdGeom.Mesh) or not material:
            raise ValueError('Native mesh or bound physics material missing')
        actual = {k: material.GetPrim().GetAttribute('omniphysics:'+v).Get() for k,v in names.items()}
        actual['damping'] = mesh.GetAttribute('omniphysics:vertexVelocityDamping').Get()
        for k,v in actual.items():
            if v is None or not np.isclose(float(v), float(sheet['physics'][k]), rtol=1e-6, atol=1e-8):
                raise ValueError(f'Native parameter mismatch: {info["prim_path"]}: {k}: {v}')
        surfaces.append(dict(mesh_path=info['prim_path'], actual_physx_parameters=actual,
            vertex_count=len(UsdGeom.Mesh(mesh).GetPointsAttr().Get())))
    kind = spec['geometry']['kind']
    expected_count = 0 if kind in ('rigid_board', 'empty') else len(expected_sheets)
    if len(surfaces) != expected_count or len(binding['infos']) != expected_count:
        raise ValueError('Native surface count differs from typed scene recipe')
    rigid = None
    wall = binding.get('wall')
    if wall:
        prim = stage.GetPrimAtPath('/World/Bimanual/RigidBarrier')
        colliders = [v for v in Usd.PrimRange(prim) if v.HasAPI(UsdPhysics.CollisionAPI)] if prim.IsValid() else []
        if len(colliders)!=1 or UsdPhysics.CollisionAPI(colliders[0]).GetCollisionEnabledAttr().Get() is False:
            raise ValueError('Expected unique enabled Native rigid barrier collider missing')
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = np.array(bounds.GetMin()), np.array(bounds.GetMax())
        if not np.allclose(hi-lo, wall['size_xyz'], atol=1e-5) or not np.allclose((hi+lo)/2, wall['center_xyz'], atol=1e-5):
            raise ValueError('Native rigid barrier bounds differ from effective recipe')
        rigid = dict(path=str(prim.GetPath()), actual_center=((hi+lo)/2).tolist(), actual_size=(hi-lo).tolist())
    if kind == 'rigid_board' and not rigid:
        raise ValueError('Rigid control contains no rigid barrier')
    if kind == 'empty' and (rigid or surfaces):
        raise ValueError('Empty control unexpectedly contains obstacle geometry')
    return dict(status='NATIVE_PHYSX_PARAMETERS_MATCH', source_config_sha256=sha(config_path),
        native_usd_sha256=sha(usd_path), physical_config_id=spec['physical_config_id'],
        geometry_kind=kind, surfaces=surfaces, rigid_barrier=rigid,
        construction_check_only_not_physics_valid=True)

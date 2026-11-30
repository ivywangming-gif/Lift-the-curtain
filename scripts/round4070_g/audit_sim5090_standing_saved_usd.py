"""Read retained USDs without Kit/PhysX; use the installed USD library paths.

This is a composition/attribute audit, never a new simulation or physics reopen.
"""
from pathlib import Path
from pxr import Usd, UsdGeom
from run_sim5090_v1 import ROOT, read, write, sha

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def main():
    rows=[]
    for run in sorted((OUT/'queue').glob('standing_v61_*')):
        path=run/'scene.usd'
        if not path.exists():continue
        stage=Usd.Stage.Open(str(path));prims=list(stage.Traverse())
        entry=dict(id=run.name,source_sha256=sha(path),composition_opened=stage is not None,
            primitive_count=len(prims),native_physics_restarted=False,
            note='Installed USD libraries only; remote ground decoration and preexisting IMU/D435 visual references emit composition warnings. Physical prim attributes are inspected, not a new dynamics run.')
        barrier=stage.GetPrimAtPath('/World/Bimanual/RigidBarrier')
        if barrier:
            bound=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeWorldBound(barrier).ComputeAlignedRange()
            entry['barrier_world_aabb']=[list(bound.GetMin()),list(bound.GetMax())]
            mesh=stage.GetPrimAtPath('/World/Bimanual/RigidBarrier/geometry/mesh')
            entry['barrier_collision_attributes']={n:mesh.GetAttribute(n).Get() for n in ('physics:collisionEnabled','physxCollision:contactOffset','physxCollision:restOffset')}
        scene=read(run/'effective_scene.json')['asset']['scene_config']
        entry['scene_id']=scene['scene_id']; entry['actual_wall_contract']=scene.get('wall')
        entry['cloth_attributes']={}
        for prim in prims:
            if str(prim.GetPath()).startswith('/World/Bimanual') and prim.GetTypeName()=='Mesh':
                entry['cloth_attributes'][str(prim.GetPath())]={a.GetName():str(a.Get()) for a in prim.GetAttributes()
                    if any(s in a.GetName().lower() for s in ('contactoffset','restoffset','collisionenabled','velocitydamping'))}
        rows.append(entry)
    write(REPORT/'STANDING_SAVED_USD_AUDIT_V62.json',dict(rows=rows,scope='Read-only local USD composition, zero Kit launches'))
    print('Read-only USDs',len(rows))


if __name__=='__main__':main()

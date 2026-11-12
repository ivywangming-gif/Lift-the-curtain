"""Intermediate density controls; outcomes require independent actual actions."""

PROFILES = {}
for index,density in ((11,225.),(12,275.)):
    physics = dict(density_kg_m3=density,damping=.05,dynamic_friction=.4,
        static_friction=.5,bend_stiffness=.02)
    for condition,scene in (('open','BI_A01_BASIC_CLOTH'),('wall','BI_B_WALL_04CM')):
        PROFILES[f'dr{index:02d}_{condition}'] = dict(scene_id=scene,plane='.38',physics=dict(physics))

"""Finite physical DR fixtures; labels always require actual candidate outcomes."""

PROFILES = {}
for index,(density,damping,friction,bend) in enumerate((
        (175.,.05,.4,.02), (325.,.05,.4,.02),
        (250.,.075,.4,.02), (250.,.10,.4,.02),
        (250.,.05,.3,.02), (250.,.05,.6,.02),
        (250.,.05,.4,.01), (250.,.05,.4,.03),
        (200.,.075,.35,.015), (300.,.075,.5,.025)),1):
    physics = dict(density_kg_m3=density,damping=damping,dynamic_friction=friction,
        static_friction=friction+.1,bend_stiffness=bend)
    for condition,scene in (('open','BI_A01_BASIC_CLOTH'),('wall','BI_B_WALL_04CM')):
        PROFILES[f'dr{index:02d}_{condition}'] = dict(scene_id=scene,plane='.38',physics=dict(physics))


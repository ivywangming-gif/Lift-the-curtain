"""Additional existing-matrix fixtures; roles fixed before any model evaluation."""

PROFILES = {}
for density in (185,195,215,235,265,285,305,315):
    for condition,scene in (('open','BI_A01_BASIC_CLOTH'),('wall','BI_B_WALL_04CM')):
        PROFILES[f'confirm{density}_{condition}'] = dict(scene_id=scene,plane='.38',
            physics=dict(density_kg_m3=float(density)),role='test',kind='parameter')

for density in (175,200,225,275):
    for side in ('left','right'):
        PROFILES[f'mirror{density}_{side}'] = dict(scene_id='BI_B_WALL_06CM',plane='.40',
            physics=dict(density_kg_m3=float(density)),side=side,kind='lateral',
            role={175:'train',200:'validation',225:'calibration',275:'test'}[density])

for name,scene in (('edge_left','BI_C_LEFT_EDGE_FIXED'),('edge_right','BI_C_RIGHT_EDGE_FIXED'),
        ('triangle','BI_C_THREE_MISSING_BOTTOM_RIGHT'),('corners','BI_C_FOUR_CORNERS')):
    PROFILES[name] = dict(scene_id=scene,plane='.40',physics=dict(density_kg_m3=175.),
        kind='parameter',role='train')

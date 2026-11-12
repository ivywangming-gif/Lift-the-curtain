"""Finite rigid controls from A02; reserve near/far test geometries before inference."""

PROFILES = {}
for millimeters,role in ((410,'train'),(420,'validation'),(430,'test'),(440,'train'),
        (460,'calibration'),(480,'test')):
    for side in ('right','left'):
        PROFILES[f'finiteboard{millimeters}_{side}'] = dict(scene_id='BI_A02_RIGID_BOARD',
            plane=f'{millimeters/1000:.3f}',side=side,role=role,kind='finite_rigid',
            width_m=.60,inner_edge_abs_y_m=.08,thickness_m=.04,height_m=2.)

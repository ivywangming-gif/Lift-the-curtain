"""Closer A02 fixtures; the frozen probe and all acceptance limits stay fixed."""

PROFILES = {}
for millimeters,role in ((376,'train'),(377,'validation'),(378,'test'),
        (379,'calibration'),(380,'test'),(381,'train')):
    for side in ('right','left'):
        PROFILES[f'nearboard{millimeters}_{side}'] = dict(scene_id='BI_A02_RIGID_BOARD',
            plane=f'{millimeters/1000:.3f}',side=side,role=role,kind='finite_rigid',
            width_m=.60,inner_edge_abs_y_m=.08,thickness_m=.04,height_m=2.)

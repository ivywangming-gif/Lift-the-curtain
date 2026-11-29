"""Physical evidence gates, never an administrative approval file."""
from sim5090_natural_v5_policy import PROTOCOL

def readiness(completed):
    live=[r for r in completed if not r.get('protocol_retired_from_current_cohort')]
    current=[r for r in live if r.get('protocol_revision')==PROTOCOL['id']]
    def valid(scene,label=None):
        return [r for r in current if r['scene_id']==scene and r['status']=='REFERENCE_AUDITED'
                and (label is None or r.get('side_label')==label)]
    basic=valid('BI_A01_BASIC_CLOTH',1)
    checks=dict(empty_complete=bool(valid('BI_A03_EMPTY_CONTROL',1)),
        ordinary_cloth_reproducible_pass=len({r['seed'] for r in basic})>=2,
        rigid_stop_recovery=bool(valid('BI_A02_RIGID_BOARD',0)),
        close_wall_stop=bool(valid('BI_B_WALL_02CM',0)),
        heavy_actual_interaction_attempt=any(r['scene_id']=='BI_D_DENSITY_VERY_HIGH' and
            r.get('actual_physics_steps',0)>0 for r in live),
        both_mirror_candidate_executors=all(any(r['scene_id']==scene and
            r['reference_side']==side and r['status']=='REFERENCE_AUDITED' for r in current)
            for scene in ('BI_C_LEFT_EDGE_FIXED','BI_C_RIGHT_EDGE_FIXED') for side in ('left','right')))
    shared=all(checks[k] for k in ('empty_complete','ordinary_cloth_reproducible_pass','rigid_stop_recovery'))
    return dict(scale_allowed=shared,representative_validation_complete=all(checks.values()),checks=checks,
        blocking=[k for k,v in checks.items() if not v],
        scope='Shared executor gates all coverage; topology/material failures isolate the affected physical configuration after representative attempts',
        ordinary_negative_timeouts_are_unlabelled=True)

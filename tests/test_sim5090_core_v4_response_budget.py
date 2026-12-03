"""Exercise real controller phase changes without initializing Kit."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/round4070_g'))
from sim5090_core_probe import CoreProbeSkills


def controller(grace=None):
    p=dict(hold_s=.4,advance_budget_s=35.,final_settle_s=4.)
    if grace is not None:p['core_v4_first_response_hold_grace_s']=grace
    c=NS(elapsed=400,dt=.005,protocol=p,phase='extend',core_phase='ADVANCE',
         target=torch.zeros(1,29),robot=NS(data=NS(joint_pos=torch.zeros(1,29),applied_torque=torch.zeros(1,29))),
         to_official=list(range(29)),elim=torch.ones(29),core_baseline=np.zeros(2),
         legal_surface_velocity=NS(max_abs_x=np.zeros(2),max_norm=np.zeros(2)),
         legal_tip_velocity=np.ones((2,3))*.05,core_stall=np.zeros(2),
         core_frozen=np.array([False,True]),core_progress=np.array([.4,.4]),core_peak_progress=np.array([.4,.4]),
         core_block_events=[dict(time_s=1.,hand=1)],path_timing=NS(duration=6.),upper=torch.zeros(1,14),motion_origin=0.)
    c.path_reference=lambda a:np.ones(14)*a
    c._fk=lambda q:np.array([[q[0],0,1],[q[7],0,1]])
    c.stationary_command=lambda desired:desired.copy()
    def transition(phase,reason):c.phase=phase;c.phase_entered=c.elapsed*c.dt;c.reason=reason
    c.transition=transition
    return c


def test_old_protocol_keeps_independent_arm_progress():
    c=controller();CoreProbeSkills.standing_commands(c)
    assert c.phase=='extend'and c.core_progress[0]>.4 and c.core_progress[1]==.4


def test_response_budget_holds_then_uses_original_continuous_return():
    c=controller(.8);CoreProbeSkills.standing_commands(c)
    assert c.phase=='hold'and c.core_cutoff_step==400
    assert not c.core_frozen[0]  # a global information budget is NOT a blocked-side label
    reached=c.core_progress.copy();c.elapsed=484
    CoreProbeSkills.standing_commands(c)
    assert c.phase=='retract'
    c.elapsed=488;CoreProbeSkills.standing_commands(c)
    assert np.all(c.core_progress<reached)and np.all(c.core_progress>0)
    assert len(c.core_block_events)==1


def test_before_grace_other_arm_can_explore():
    c=controller(.8);c.elapsed=340
    CoreProbeSkills.standing_commands(c)
    assert c.phase=='extend'and c.core_progress[0]>.4


def test_quality_annotation_never_waives_physical_or_return_failures():
    from sim5090_core_v4_dataset import clean_complete
    r=dict(phase='complete',physical_error=None,technical_error=None,failures=[],
           acceptance=dict(full_return=True,motion_quality=False))
    c=dict(probe_complete=True)
    assert not clean_complete(r,c)  # positive/reference admission unchanged
    assert clean_complete(r,c,quality_required=False)
    for field,value in [('physical_error','guard'),('technical_error','timeout'),('failures',[{'error':'motor'}])]:
        failed=dict(r,**{field:value})
        assert not clean_complete(failed,c,quality_required=False)
    assert not clean_complete(dict(r,acceptance=dict(full_return=False)),c,quality_required=False)
    assert not clean_complete(r,dict(probe_complete=False),quality_required=False)

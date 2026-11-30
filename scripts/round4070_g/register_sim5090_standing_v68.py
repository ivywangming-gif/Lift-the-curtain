"""Correct observed joint-return load growth; test actual disengagement."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v68.json'
    if target.exists():return read(target)
    protocol=read(OUT/'standing_protocol_v10_depth_guard.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V11_ENCODER_RETREAT',encoder_cartesian_retract=True,
        parent_protocol_sha256=sha(OUT/'standing_protocol_v10_depth_guard.json'),
        retreat='Original FALCON lower control; encoder-only URDF tip DLS retreat at25mm/s reference speed,20ms updates,35mm damping,40mrad max target-to-encoder offset and unchanged0.15rad/s PD target slew. Orientation held, no Actor residual reload during retreat/recovered. No root-position or obstacle state input to retreat.',
        reason='V65 board program ended but actual hands remained at plate and tracking grew0.24/0.27rad.2/4/6/8 walls reloaded wrist targets after hold when joint-interpolated return resumed. Program completion is not physical disengagement.',
        failure_evidence_sha256={n:sha(OUT/'queue'/n/'standing_result.json') for n in ('standing_v65_rigid','standing_v65_wall02','standing_v65_wall04')})
    p=OUT/'standing_protocol_v11_encoder_retreat.json';write(p,protocol)
    prior=read(OUT/'skill_queue_v67.json');base=deepcopy(next(j for j in prior['jobs'] if j['id']=='standing_v65_rigid'))
    overrides={n:dict(standing_protocol=str(p),unstarted_repair_reason='Use actual encoder Cartesian retreat, not joint-interpolated return; Native has not started this ID.') for n in ('standing_v67_empty_bounded','standing_v67_nowall_bounded')}
    jobs=[job(base,'standing_v68_'+name,7210,test='contact',protocol=p,kind=kind,scene=scene,stand_off=stand,episode_s=55.,rate=.15)
          for name,kind,scene,stand in [('rigid_encoder_retreat','rigid','BI_A01_BASIC_CLOTH',.440),('wall02_encoder_retreat','normal','BI_B_WALL_02CM',.420)]]
    for j in jobs:j['requires_standing_motion_jobs']=['standing_v67_empty_bounded']
    m=append_batch(jobs,'Specific evidenced correction: joint-return phase reloads wrist PD targets; board completion was not actual retraction, hidden-wall failures occur after STOP. Two extra finite tests of encoder Cartesian retreat on board and2cm wall. Rescope two still-unstarted conditional tests to the same corrected retreat. Extend the current self-imposed16-call window to18 to include these2 mechanism-essential tests plus video, with all old ledger events preserved; no PPO or administrative approval added.',pending_overrides=overrides)
    snapshot=Path(m['source_snapshot'])
    for name in ('sim5090_standing_preflight.py','sim5090_standing_retract.py'):(snapshot/name).write_bytes((HERE/name).read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=18,registered_physics_to_date=16,render_allowance=2,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

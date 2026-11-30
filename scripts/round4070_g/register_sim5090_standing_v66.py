"""One live RGB-D brake/probe test of the repaired original-policy posture."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v66.json'
    if target.exists():return read(target)
    protocol=read(OUT/'standing_protocol_v8_aligned_native_tip.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V9_LIVE_RGBD',
        parent_protocol_sha256=sha(OUT/'standing_protocol_v8_aligned_native_tip.json'),
        isolated_stationary_contact=False,rgbd_control_used=True,
        approach_speed_mps=.12,walking_brake_before_nearfield_gap_m=0.,
        motion_revision_reason='Old0.22m/s walk produced0.317m/s hand-surface speed before braking. Test ordinary bounded0.12m/s approach with unchanged0.20surface cap; not the old0.025m/s continuous probing crawl. Standing probe still commands zero legs. Stop distance uses current measured odometry velocity, with no duplicate image-age travel.',
        initial_elbow_rad=[protocol['initial_upper_reference'][3],protocol['initial_upper_reference'][10]],
        initial_posture_change='Actual V64/V65 fixed native-tip calibration, yaw/waist compensation; unchanged original actor.',
        controlled_initial_stance=False)
    for stale in ('extended_analytic_palm_root_m','initial_analytic_palm_root_m','initial_elbow_min_rad','revision_reason','initial_palm_root_m','offline_fit_status','controlled_stand_off_m'):
        protocol.pop(stale,None)
    p=OUT/'standing_protocol_v9_live_rgbd.json';write(p,protocol)
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v65.json')['jobs'] if j['id']=='standing_v65_nowall'))
    base.pop('requires_standing_motion_jobs',None)
    task=job(base,'standing_v66_rgbd_brake_probe',7220,test='contact',protocol=p,
        scene='BI_A01_BASIC_CLOTH',stand_off=1.20,episode_s=65.,rate=.15)
    task['requires_standing_motion_jobs']=['standing_v65_empty_pair']
    m=append_batch([task],'One independent Native onboard RGBD approach/early brake/standing probe test. Explicit0.12m/s request chosen from observed0.317 surface peak at0.22, no cap relaxed, no ultra-slow walking or PPO. Repaired references, initial command height and live target ROI. Within16-call repair window.')
    snapshot=Path(m['source_snapshot']);(snapshot/'sim5090_standing_preflight.py').write_bytes((HERE/'sim5090_standing_preflight.py').read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=16,registered_physics_to_date=12,render_allowance=2,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

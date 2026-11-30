"""One final RGB-D braking-boundary repair test, justified by exact telemetry."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v69.json'
    if target.exists():return read(target)
    failure=read(OUT/'queue/standing_v66_rgbd_brake_probe/standing_result.json')
    if failure['physical_error']!='HAND_SURFACE_NEARFIELD_SPEED_LIMIT':raise ValueError('RGBD_FAILURE_EVIDENCE_REQUIRED')
    protocol=read(OUT/'standing_protocol_v11_encoder_retreat.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V12_RGBD_BRAKE_MARGIN',
        rgbd_control_used=True,isolated_stationary_contact=False,
        approach_speed_mps=.12,walking_brake_before_nearfield_gap_m=.20,
        docked_extension_start_gap_m=.20,
        rgbd_revision='V66 exact 200Hz trigger at19.335s occurred at the .15m native nearfield boundary before the next RGB frame/controller decision. Current visual gap .1526m, filtered speed .1486m/s, odometry uncertainty .0613m, predicted threshold .1189m. Brake at .20m boundary while retaining live prediction and all physical guards. Permit arm-only extension after full stop when current gap<=.20m; no further walking reapproach in nearfield. At .12m/s measured walking, unchanged0.20m/s surface cap, stop may occur earlier. No hidden wall input.',
        triggering_failure_sha256=sha(OUT/'queue/standing_v66_rgbd_brake_probe/standing_result.json'),
        parent_protocol_sha256=sha(OUT/'standing_protocol_v11_encoder_retreat.json'))
    p=OUT/'standing_protocol_v12_rgbd_brake_margin.json';write(p,protocol)
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v66.json')['jobs'] if j['id']=='standing_v66_rgbd_brake_probe'))
    base.pop('requires_standing_motion_jobs',None)
    task=job(base,'standing_v69_rgbd_brake_margin',7221,test='contact',protocol=p,
        scene='BI_A01_BASIC_CLOTH',stand_off=1.20,episode_s=65.,rate=.15)
    task['requires_standing_motion_jobs']=['standing_v65_empty_pair']
    m=append_batch([task],'One bounded RGBD brake retest: measured V66 surface-speed protection preceded next controller decision by a margin of 4.5cm, with odometry uncertainty6.1cm. Add20cm earlier visual brake and allow stopped arm extension from<=20cm; unchanged speed and contact guards. This uses the one remaining physics allowance in current18-call window; no PPO.',)
    snapshot=Path(m['source_snapshot']);(snapshot/'sim5090_standing_preflight.py').write_bytes((HERE/'sim5090_standing_preflight.py').read_bytes());(snapshot/'sim5090_standing_retract.py').write_bytes((HERE/'sim5090_standing_retract.py').read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=18,registered_physics_to_date=17,render_allowance=1,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

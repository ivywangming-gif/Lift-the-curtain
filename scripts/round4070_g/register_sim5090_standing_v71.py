"""Last two actual tests of the diagnosed weak Cartesian servo, no training."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v71.json'
    if target.exists():return read(target)
    protocol=read(OUT/'standing_protocol_v13_quiet_bias_retreat.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V14_BOUNDED_CARTESIAN_SERVO',integrating_cartesian_servo=True,
        parent_protocol_sha256=sha(OUT/'standing_protocol_v13_quiet_bias_retreat.json'),
        reason='V70 quiet offset alone still lets hands sag. Encoder-reset target produces bounded weak spring, not persistent Cartesian pose control. Integrate DLS correction into previous PD reference, retaining0.15rad/s target slew and antiwindup offset<=0.12rad around measured quiet-support target. Preserve quiet support also during per-side STOP unloading. No motor/effort/speed cap relaxed.',
        failure_result_sha256=sha(OUT/'queue/standing_v70_empty_bias/standing_result.json'))
    p=OUT/'standing_protocol_v14_bounded_cartesian_servo.json';write(p,protocol)
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v70.json')['jobs'] if j['id']=='standing_v65_rigid'))
    jobs=[]
    for name,kind,scene,stand in [('empty_servo','empty',None,.420),('rigid_servo','rigid','BI_A01_BASIC_CLOTH',.440)]:
        j=job(base,'standing_v71_'+name,7210,test='contact',protocol=p,kind=kind,scene=scene,stand_off=stand,episode_s=55.,rate=.15)
        j['requires_standing_motion_jobs']=['standing_v65_empty_pair'] if kind=='empty' else ['standing_v71_empty_servo']
        jobs.append(j)
    m=append_batch(jobs,'Final2 targeted controller checks: V70 proves quiet bias alone insufficient; weak encoder-reset servo loses holding height. Correct bounded integrated Cartesian PD reference, preserve quiet support duringSTOP, validate empty then board. Explicit finite repair cap23calls=22physics+1render (old ceiling163 ->186), no PPO. Further unresolved conditions will be isolated and reported, not retried unchanged.')
    snapshot=Path(m['source_snapshot'])
    for name in ('sim5090_standing_preflight.py','sim5090_standing_retract.py'):(snapshot/name).write_bytes((HERE/name).read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=23,registered_physics_to_date=22,render_allowance=1,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

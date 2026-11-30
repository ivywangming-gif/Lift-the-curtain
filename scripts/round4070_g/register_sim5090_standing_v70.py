"""Final three bias-preserving retreat tests, not a restart or training queue."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v70.json'
    if target.exists():return read(target)
    protocol=read(OUT/'standing_protocol_v11_encoder_retreat.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V13_QUIET_PD_BIAS',
        parent_protocol_sha256=sha(OUT/'standing_protocol_v11_encoder_retreat.json'),
        correction='V68 encoder DLS correctly computes backwards increment, but setting target to q+delta removes original quiet gravity-support tracking offset; actual arm height drops0.5m. Preserve the measured13-14s quiet-hold PD offset per joint, then add bounded encoder DLS retreat. No Actor/model/force-limit change.',
        failure_result_sha256=sha(OUT/'queue/standing_v68_rigid_encoder_retreat/standing_result.json'))
    p=OUT/'standing_protocol_v13_quiet_bias_retreat.json';write(p,protocol)
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v69.json')['jobs'] if j['id']=='standing_v65_rigid'))
    jobs=[]
    for name,kind,scene,stand in [('empty_bias','empty',None,.420),('rigid_bias','rigid','BI_A01_BASIC_CLOTH',.440),('wall02_bias','normal','BI_B_WALL_02CM',.420)]:
        j=job(base,'standing_v70_'+name,7210,test='contact',protocol=p,kind=kind,scene=scene,stand_off=stand,episode_s=55.,rate=.15)
        j['requires_standing_motion_jobs']=['standing_v65_empty_pair'] if kind=='empty' else ['standing_v70_empty_bias']
        jobs.append(j)
    m=append_batch(jobs,'Three bounded actual tests required by V68 discovered controller defect: encoder-only target removed gravity-support PD offset and let arms fall. Add quiet measured bias, validate empty then board/2cm wall. Preserve all failed data; no repeat without source repair. Explicit current repair window grows from18 to21 calls (20physics+1render), ceiling184 from old163, zero PPO; no other tasks appended.')
    snapshot=Path(m['source_snapshot'])
    for name in ('sim5090_standing_preflight.py','sim5090_standing_retract.py'):(snapshot/name).write_bytes((HERE/name).read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=21,registered_physics_to_date=20,render_allowance=1,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

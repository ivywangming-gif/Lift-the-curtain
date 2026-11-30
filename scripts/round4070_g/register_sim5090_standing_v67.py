"""Two conditional tests of bounded depth after the actual late no-wall guard."""
from copy import deepcopy
from pathlib import Path
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT,HERE
from run_sim5090_v1 import ROOT,read,write,sha


def register():
    target=OUT/'skill_queue_v67.json'
    if target.exists():return read(target)
    failure=read(OUT/'queue/standing_v65_nowall/standing_result.json')
    if failure['physical_error']!='HAND_SURFACE_NEARFIELD_SPEED_LIMIT':raise ValueError('SPECIFIC_FAILURE_EVIDENCE_REQUIRED')
    protocol=read(OUT/'standing_protocol_v8_aligned_native_tip.json')
    protocol.update(schema='SIM5090_STANDING_PROTOCOL_V10_BOUNDED_SIMULATION_GUARD',
        parent_protocol_sha256=sha(OUT/'standing_protocol_v8_aligned_native_tip.json'),
        simulation_safety_depth_ceiling_m=.095,
        guard_rationale='V65 nowall exceeded nominal0.10m, reaching0.13m before24.88s rotational surface guard. Add a conservative95mm simulated depth-budget stop per side and the already validated actual-PD-load release. Geometry truth is simulation protection only; not deployed model input or traversability label. All hard speed/effort/penetration guards unchanged.',
        triggering_result_sha256=sha(OUT/'queue/standing_v65_nowall/standing_result.json'))
    p=OUT/'standing_protocol_v10_depth_guard.json';write(p,protocol)
    base=deepcopy(next(j for j in read(OUT/'skill_queue_v66.json')['jobs'] if j['id']=='standing_v65_nowall'))
    tasks=[job(base,'standing_v67_'+name,7210,test='contact',protocol=p,kind=kind,scene=scene,stand_off=.42,episode_s=55.,rate=.15)
           for name,kind,scene in [('empty_bounded','empty',None),('nowall_bounded','normal','BI_B_WALL_NOWALL')]]
    tasks[0]['requires_standing_motion_jobs']=['standing_v65_empty_pair']
    tasks[1]['requires_standing_motion_jobs']=['standing_v67_empty_bounded']
    m=append_batch(tasks,'Two conditional repair slots: specific V65 late no-wall0.13m overshoot and surface-rotation failure. Enforce a95mm per-side simulation safety depth budget, unchanged hard guards, same state/seed/references. Empty paired verification then actual curtain STOP/retract; no PPO, labels or hidden-wall-dependent action. Total14physics+one planned render within16-call window.')
    snapshot=Path(m['source_snapshot']);(snapshot/'sim5090_standing_preflight.py').write_bytes((HERE/'sim5090_standing_preflight.py').read_bytes())
    m['sources']={str(f.relative_to(ROOT)):sha(f) for f in snapshot.iterdir() if f.is_file()}
    m['owner_current_bounded_window']=dict(previous_ceiling=163,max_additional_native=16,registered_physics_to_date=14,render_allowance=2,PPO_added=0)
    write(target,m);return m


if __name__=='__main__':print(register()['schema'])

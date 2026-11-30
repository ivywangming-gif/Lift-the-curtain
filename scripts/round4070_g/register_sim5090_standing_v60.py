"""Snapshot the empty-scene listener repair; use the last two conditional calls."""
from copy import deepcopy
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job
from run_sim5090_falcon_skill_queue import OUT
from run_sim5090_v1 import read,write


def register():
    target=OUT/'skill_queue_v60.json'
    if target.exists():return read(target)
    state=read(OUT/'PROGRESS_CHECKPOINT.json')
    if state.get('current_job'):raise RuntimeError('WAIT_FOR_TASK_BOUNDARY')
    prior=read(OUT/'skill_queue_v59.json');base=next(deepcopy(j) for j in prior['jobs']
        if j['id']=='standing_v58_E1_flexed_start_empty')
    new=[job(base,'standing_v60_E1_baseline_empty',7100,test='reach',kind='empty',
             protocol=OUT/'standing_protocol_v5_brake_measured.json'),
         job(base,'standing_v60_E1_flexed_empty',7100,test='reach',kind='empty',
             protocol=OUT/'standing_protocol_v6_controlled_stance.json')]
    manifest=append_batch(new,
        'Repair actual empty-scene initialization failure: wall-listener condition accessed absent asset. '
        'Use getattr empty fallback, preserve the failed V58 directories, run two fresh matched empty references. '
        'Pending contact/hidden-wall jobs receive a new source snapshot. E5 requires actual empty extension/retract '
        'and normal-curtain completion; independent board/asymmetric branches keep their own safety gates. '
        'Use the last2 of8 authorized conditional calls; Native cumulative ceiling163=131+24+8, PPO unchanged.')
    completed={r['id'] for r in state['completed']}
    old=[j for j in manifest['jobs'] if j['id'] in completed]
    pending=[j for j in manifest['jobs'] if j['id'] not in completed and j['id'] not in {n['id'] for n in new}]
    for entry in pending:
        entry['requires_standing_motion_jobs']=['standing_v60_E1_flexed_empty']
        if '_E5_' in entry['id']:
            entry['requires_standing_motion_jobs'].append('standing_v58_E4_normal_curtain')
    manifest['jobs']=old+new+pending
    manifest['conditional_repair_reserve']=dict(authorized=8,used=8,remaining=0)
    manifest['new_native_cap_this_request']=32
    manifest['no_further_budget_extension_without_new_owner_instruction']=True
    write(target,manifest)
    ledger=read(OUT/'budget_ledger.json');event=ledger['events'][-1]
    event.update(conditional_reserve_authorized=8,conditional_reserve_used=8,conditional_reserve_remaining=0,
        new_total_native_invocations=163,
        authorization='Owner conditional reserve, final2 calls for specific empty-scene missing-asset initialization repair')
    write(OUT/'budget_ledger.json',ledger)
    return manifest


if __name__=='__main__':
    m=register();print(m['schema'],m['source_snapshot'],m['conditional_repair_reserve'])

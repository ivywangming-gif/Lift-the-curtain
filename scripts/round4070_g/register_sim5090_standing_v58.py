"""Register fresh task IDs after V57's no-Kit CLI failure; preserve every old run."""
from copy import deepcopy

from run_sim5090_v1 import read,write,sha
from run_sim5090_falcon_skill_queue import OUT
from register_sim5090_standing import append_batch
from register_sim5090_standing_v57 import job


def register():
    target=OUT/'skill_queue_v58.json'
    if target.exists():return read(target)
    prior=read(OUT/'skill_queue_v57.json')
    state=read(OUT/'PROGRESS_CHECKPOINT.json')
    bad={r['id']:r for r in state.get('completed',[])
         if r['id'].startswith('standing_v57_') and r.get('status')=='TECHNICAL_FAILURE'}
    if len(bad)!=15 or any('No such file or directory' not in str(r.get('reason')) for r in bad.values()):
        raise RuntimeError('V57_FAILURES_REQUIRE_EXACT_NO_KIT_CLI_EVIDENCE')
    base=deepcopy(next(j for j in prior['jobs'] if j['id']=='standing_v57_E3_rgbd_tracked_dock'))
    base.pop('checkpoint',None);base.pop('updates',None)
    root=OUT
    rgbd=root/'standing_protocol_v6_rgbd.json'
    isolated=root/'standing_protocol_v6_controlled_stance.json'
    if not rgbd.is_file() or not isolated.is_file():
        raise RuntimeError('V57_PROTOCOL_SNAPSHOT_MISSING')
    jobs=[
        job(base,'standing_v58_E1_baseline_pose_empty',7100,test='reach',
            protocol=root/'standing_protocol_v5_brake_measured.json',kind='empty',stand_off=.44),
        job(base,'standing_v58_E1_flexed_start_empty',7100,test='reach',
            protocol=isolated,kind='empty',stand_off=.44),
        job(base,'standing_v58_E3_rgbd_tracked_dock',7101,test='dock',
            protocol=rgbd,scene='BI_A01_BASIC_CLOTH',stand_off=1.20,episode_s=65.),
        job(base,'standing_v58_E4_empty_pair',7110,test='contact',protocol=isolated,kind='empty'),
        job(base,'standing_v58_E4_normal_curtain',7110,test='contact',protocol=isolated,scene='BI_A01_BASIC_CLOTH'),
        job(base,'standing_v58_E4_rigid_board',7110,test='contact',protocol=isolated,
            kind='rigid',scene='BI_A01_BASIC_CLOTH'),
        job(base,'standing_v58_E4_left_fixed',7111,test='contact',protocol=isolated,scene='BI_C_LEFT_EDGE_FIXED'),
        job(base,'standing_v58_E4_right_fixed',7111,test='contact',protocol=isolated,scene='BI_C_RIGHT_EDGE_FIXED'),
    ]
    for scene in ('BI_B_WALL_NOWALL','BI_B_WALL_02CM','BI_B_WALL_04CM',
                  'BI_B_WALL_06CM','BI_B_WALL_08CM'):
        jobs.append(job(base,'standing_v58_E5_'+scene.lower(),7120,test='contact',
                        protocol=isolated,scene=scene))
    jobs.extend([
        job(base,'standing_v58_E5_nowall_repeat_seed7121',7121,test='contact',
            protocol=isolated,scene='BI_B_WALL_NOWALL'),
        job(base,'standing_v58_E5_wall02_repeat_seed7121',7121,test='contact',
            protocol=isolated,scene='BI_B_WALL_02CM'),
    ])
    reason=('New task IDs replace the V57 CLI-only failures. V57 had zero completed Isaac physics steps; its failed run directories and logs remain untouched. '
            'Checkpoint/update options are omitted for original-FALCON eval. V58 executes the same finite 15-task scientific scope with '
            'the corrected CLI and versioned status outputs; no policy, speed limit, physical guard or PPO update changed.')
    manifest=append_batch(jobs,reason)
    manifest.update(schema='SIM5090_STANDING_V58',
        replaces_failed_task_ids=list(bad),v57_failure_class='CLI parsed literal checkpoint=None before Kit; zero Native physics steps',
        v57_failed_directories_preserved=True,
        new_native_cap=24,new_native_invocations=len(jobs),
        conditional_repair_reserve=8,conditional_reserve_requires_specific_new_physics_failure=True,
        rgbd_protocol_sha256=sha(rgbd),controlled_stance_protocol_sha256=sha(isolated),
        status_report_paths=dict(markdown='research/round4070_comprehensive_traversability/sim5090_skills_v1/LIVE_STATUS_58_ZH.md',
                                 comparison_csv='research/round4070_comprehensive_traversability/sim5090_skills_v1/BASELINE_VS_ADAPTATION_58.csv'))
    write(target,manifest)
    ledger_path=OUT/'budget_ledger.json';ledger=read(ledger_path);event=ledger['events'][-1]
    # V57 reserved 15 of the 24 authorized additional calls. The no-Kit
    # failures are kept in history; raise the ceiling by only the remaining 9.
    event['registered_new_batch_cap']=24
    event['uncommitted_conditional_repair_reserve']=8
    ledger['events'].append(dict(version=event['version']+1,utc=manifest['revision_utc'],
        additional_native_invocations=9,new_total_native_invocations=155,
        additional_training_updates=0,new_total_training_updates=event['new_total_training_updates'],
        used_native_invocations_before_increment=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log'))),
        used_training_updates_before_increment=1418,
        authorization='Owner-authorized current revision, maximum 24 new Native invocations plus conditional 8 repair calls',
        reason='Raise V57 ceiling146 by the remaining9 of the already authorized24-call batch after V57 CLI failures; V58 replaces their task IDs without resetting history. PPO remains0.',
        cumulative_native_budget_preserved=True,conditional_repair_reserve=8))
    write(ledger_path,ledger)
    return manifest


if __name__=='__main__':
    m=register()
    print(m['schema'],m['new_native_invocations'],m['source_snapshot'])

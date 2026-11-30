"""Reproducible offline audit of the finite V57--V62 standing revision.

Never starts Kit, rewrites an original trial, assigns passage labels or trains.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import json

import numpy as np
from scipy.spatial.transform import Rotation

from run_sim5090_v1 import ROOT, read, write, sha
from analyze_sim5090_foundation import load_raw
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER, JOINT_EFFORT_LIMIT

OUT = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT = ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
LIBRARY = ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
PREFIXES = ('standing_v57_', 'standing_v58_', 'standing_v60_', 'standing_v61_')


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def native_envelope(z, body_names):
    # Actual native geometry, sampled at 10Hz. This is retrospective audit.
    selected = np.arange(0, len(z['time_s']), 20)
    pos, quat = z['body_pos'][selected], z['body_quat'][selected]
    front = {}
    for part in read(LIBRARY)['parts']:
        b = body_names.index(part['body_name'])
        rot = Rotation.from_quat(quat[:, b][:, [1, 2, 3, 0]]).as_matrix()
        if part['type'] == 'convex':
            support = np.max(np.einsum('tij,vj->tvi', rot, part['vertices_body_m'])[:, :, 0], axis=1)+pos[:, b, 0]
        elif part['type'] == 'sphere':
            support = (np.einsum('tij,j->ti', rot, part['center_body_m'])+pos[:, b])[:, 0]+part['radius_m']
        else:
            axis = np.einsum('tij,j->ti', rot, part['axis_body'])
            center = np.einsum('tij,j->ti', rot, part['center_body_m'])+pos[:, b]
            support = center[:, 0]+abs(axis[:, 0])*part['half_height_m']+part['radius_m']*np.sqrt(np.maximum(0, 1-axis[:, 0]**2))
        front[part['body_name']] = np.maximum(front.get(part['body_name'], -np.inf), support)
    names = [n for n in front if 'rubber_hand' not in n]
    values = np.array([front[n] for n in names])
    nonhand = values.max(0)
    active = z['phase'][selected] == 'extend'
    if not active.any(): active = np.ones(len(selected), bool)
    limiting = names[int(np.argmax(values[:, active].max(1)))]
    return dict(sample_hz=10, scope='Observed extend phase, otherwise recorded initialization only; not continuous-time certification',
        limiting_nonhand_part=limiting,
        min_nonhand_plane_gap_m=float(np.min(.72-nonhand[active])),
        min_knee_plane_gap_m=float(np.min(.72-np.maximum(front['left_knee_link'], front['right_knee_link'])[active])),
        min_each_hand_lead_over_nonhand_m=[float(np.min(front[s+'_rubber_hand'][active]-nonhand[active])) for s in ('left','right')])


def physics(run):
    z = dict(np.load(run/'standing_trace.npz'))
    raw = load_raw(run)
    cfg, result, summary, contract = [read(run/n) for n in ('run_config.json','standing_result.json','summary.json','native_contract.json')]
    if not np.array_equal(z['time_s'], raw['time']): raise ValueError('TRACE_RAW_TIME_MISMATCH')
    order = [contract['joint_names'].index(n) for n in OFFICIAL_POLICY_JOINT_ORDER]
    q, cmd = raw['q'][:, 0, order], raw['q_cmd'][:, 0, order]
    tracking = np.sqrt(np.mean((cmd[:, 15:].reshape(-1, 2, 7)-q[:, 15:].reshape(-1, 2, 7))**2, axis=-1))
    effort = (np.abs(raw['effort'][:, 0, order])/np.asarray(JOINT_EFFORT_LIMIT))[:, 15:].reshape(-1, 2, 7).max(-1)
    index = read(run/'proprio_200hz/index.json')
    chunks = {c['path']: dict(sha256=c['sha256'], verified=sha(c['path']) == c['sha256']) for c in index['chunks']}
    t, phase, root = z['time_s'], z['phase'], z['root']
    fail = result.get('failure_sample') or {}
    row = dict(id=run.name, task=cfg['standing_test'], native_physics_steps=summary['native_physics_steps'],
        motion_program_complete=result['program_complete'], physical_error=result['physical_error'],
        classification='MOTION_PROGRAM_COMPLETE_NOT_STAGE_CERTIFICATION' if result['program_complete'] else 'PHYSICAL_PROTECTION_STOP',
        controlled_initial_stance=cfg['standing_test']=='contact',
        no_traversability_label_generated=True, start_height_command_m=float(z['height_command'][0]),
        actual_phases={str(p): float(np.sum(phase==p)*.005) for p in np.unique(phase)},
        source=dict(run_config_sha256=sha(run/'run_config.json'), result_sha256=sha(run/'standing_result.json'),
            trace_sha256=sha(run/'standing_trace.npz'), raw_index_sha256=sha(run/'proprio_200hz/index.json'),
            native_usd_sha256=sha(run/'scene.usd'), chunks=chunks,
            initial_pose_sha256=sha(cfg['initial_pose']), protocol_sha256=sha(cfg['standing_protocol'])),
        actual_timestamps_continuous_200hz=bool(np.allclose(np.diff(t),.005,atol=1.e-8)),
        failure_exact={k:fail.get(k) for k in ('time_s','phase','hand','hand_surface_max_abs_x_speed_mps','hand_surface_max_speed_mps','root_state')},
        board_contact_records=len(result.get('board_contact_records', [])), resource_peak=summary['resource_peak'],
        envelope_10hz=native_envelope(z, contract['body_names']))
    if fail and 'hand_link_velocity' in z:
        h=fail.get('hand')
        if h is None:h=int(np.argmax(fail['hand_surface_max_abs_x_speed_mps']))
        surface=np.array(fail['hand_surface_velocity_mps'][h]);vertex=int(np.argmax(abs(surface[:,0])))
        row['failure_velocity_decomposition']=dict(hand=h,vertex=vertex,
            native_link_mps=z['hand_link_velocity'][-1,h].tolist(),
            native_angular_rad_s=z['hand_link_angular_velocity'][-1,h].tolist(),
            rotational_offset_velocity_mps=(surface[vertex]-z['hand_link_velocity'][-1,h]).tolist(),
            exact_surface_velocity_mps=surface[vertex].tolist(),
            same_recorded_time=abs(float(z['time_s'][-1])-float(fail['time_s']))<1.e-8)
    for p in np.unique(phase):
        ids=np.flatnonzero(phase==p); a,b=ids[0],ids[-1]
        row.setdefault('phase_metrics',{})[str(p)]=dict(
            fixed_tip_delta_x_each_m=(z['tip'][b,:,0]-z['tip'][a,:,0]).tolist(),
            fixed_tip_max_depth_from_nominal_plane_each_m=(z['tip'][ids,:,0]-.72).max(0).tolist(),
            fixed_tip_gap_at_start_each_m=(.72-z['tip'][a,:,0]).tolist(),
            pelvis_delta_m=(root[b,:3]-root[a,:3]).tolist(), pelvis_mean_m=float(root[ids,2].mean()),
            knee_mean_rad=q[ids][:,[3,9]].mean(0).tolist(),
            palm_gap_mean_m=float(np.mean(z['palm'][ids,0,1]-z['palm'][ids,1,1])),
            tracking_rms_each_rad=np.sqrt(np.mean(tracking[ids]**2,axis=0)).tolist(),
            effort_peak_each_fraction=effort[ids].max(0).tolist())
    if len(t)>100:
        tail=t>=t[-1]-.5
        row['failure_window_500ms']=dict(tracking_peak_each_rad=tracking[tail].max(0).tolist(),effort_peak_each_fraction=effort[tail].max(0).tolist(),
            actor_max_step=float(np.max(abs(np.diff(raw['action'][tail,0],axis=0)))),
            reference_max_step_rad=float(np.max(abs(np.diff(raw['upper_ref'][tail,0],axis=0)))),
            pd_target_max_step_rad=float(np.max(abs(np.diff(cmd[tail,15:],axis=0)))))
    clothpath=run/'cloth_states.npz'
    if clothpath.exists():
        c=dict(np.load(clothpath)); cids=np.array([np.argmin(abs(t-v)) for v in c['time']]); nodes=c['positions']
        baseline=int(np.argmin(abs(c['time']-13.9)))
        row['cloth_motion_10hz']=dict(recorded_samples=len(nodes),first_time_s=float(c['time'][0]),last_time_s=float(c['time'][-1]),
            max_node_delta_from_preprobe_m=float(np.linalg.norm(nodes-nodes[baseline],axis=-1).max()),
            max_node_x_delta_from_preprobe_m=float(np.max(abs(nodes[:,:,0]-nodes[baseline,:,0]))),
            nearest_recorded_node_to_fixed_tip_each_m=[float(np.linalg.norm(nodes-z['tip'][cids,h,None],axis=-1).min()) for h in range(2)],
            preprobe_baseline_available=bool(c['time'][-1]>=13.9),
            limitations='Node distances are sampled/coarse, not exact surface clearance or causal proof of contact. Runs ending before13.9s lack a true preprobe baseline.',sha256=sha(clothpath))
        row['cloth_guard']=read(run/'cloth_skill_result.json').get('guard')
    cache=dict(z=z,raw=raw,tracking=tracking,effort=effort,q=q,cmd=cmd)
    return clean(row), cache


def rgbd(run):
    data=read(run/'standing_rgbd_result.json'); rows=data['records']
    lat=np.array([v['total_latency_s'] for v in rows]); source=Counter(v.get('mask_source','UNKNOWN') for v in rows)
    r=dict(id=run.name,frames=len(rows),mask_sources=dict(source),
        frontal_fresh_frames=sum(v.get('docking_surface_fresh',False) for v in rows),
        full_edge_valid_frames=sum(v['valid'] for v in rows),
        warm_processing_median_s=float(np.median(lat[1:])),warm_processing_p95_s=float(np.quantile(lat[1:],.95)),
        processing_under030_fraction=float(np.mean(lat<=.30)),
        physical_image_interval_median_s=float(np.median(np.diff([v['simulation_time_s'] for v in rows]))),
        observed_wall_fps=(len(rows)-1)/(rows[-1]['wall_time_s']-rows[0]['wall_time_s']),
        wall_frame_age_median_s=float(np.median([v['wall_frame_age_s'] for v in rows])),
        encoder_torso_fk_error_median_m=float(np.median([v['encoder_torso_fk_position_error_m'] for v in rows])),
        depth_world_plane_abs_error_median_m=float(np.median([v['depth_plane_audit_median_abs_error_m'] for v in rows])),
        robot_pixels_removed_total=sum(v['removed_robot_pixels'] for v in rows),
        events=data['events'],stop_intervals=[],last_real_frame=rows[-1],
        note='simulation_frame_age_s in this snapshot is capture interval, not actual age. Read physical capture timestamps and dock_decisions image_sim_age_s. Paused inference does not advance physics.',
        source_sha256=sha(run/'standing_rgbd_result.json'))
    return clean(r)


def first_sustained(times, condition, duration=.10):
    count=0
    for i,valid in enumerate(condition):
        count=count+1 if valid else 0
        if count>=round(duration/.005): return float(times[i-count+1])
    return None


def figures(cache, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for name,label in [('standing_v60_E1_baseline_empty','Previous initial pose'),('standing_v60_E1_flexed_empty','More elbow reserve')]:
        d=cache[name];z=d['z'];m=(z['time_s']>=12)&(z['time_s']<=34);t=z['time_s'][m]
        for h in range(2):
            axes[0,h].plot(t,z['tip'][m,h,0]-.72,label=label)
            axes[1,h].plot(t,d['tracking'][m,h],label=label)
        axes[0,2].plot(t,z['root'][m,2],label=label)
        axes[1,2].plot(t,z['root'][m,0]-z['root'][np.argmin(abs(z['time_s']-14)),0],label=label)
    titles=['Left fixed-tip depth (m)','Right fixed-tip depth (m)','Actual pelvis height (m)', 'Left arm motor RMS error (rad)','Right arm motor RMS error (rad)','Pelvis X from probe start (m)']
    for ax,title in zip(axes.flat,titles): ax.set(title=title,xlabel='Actual simulation time (s)');ax.grid(alpha=.3);ax.legend(fontsize=8)
    fig.suptitle('Matched empty-space runs: original FALCON, 0.77m height command; no autonomous dock')
    fig.savefig(REPORT/'STANDING_WORKSPACE_REVISION_V62.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(14,11),layout='constrained')
    comparisons=[];base=cache['standing_v61_E5_nowall_control']
    for name,label in [('standing_v61_E5_nowall_control','No wall'), *[(f'standing_v61_E5_wall{g:02d}',f'{g}cm wall') for g in (2,4,6,8)]]:
        d=cache[name];z=d['z'];m=z['time_s']>=13.5
        for h in range(2):
            axes[0,h].plot(z['time_s'][m]-14,z['tip'][m,h,0]-.72,label=label)
            axes[1,h].plot(z['time_s'][m]-14,d['tracking'][m,h],label=label)
            axes[2,h].plot(z['time_s'][m]-14,d['effort'][m,h],label=label)
        if name.endswith('control'):continue
        n=min(len(z['time_s']),len(base['z']['time_s']));ts=z['time_s'][:n]
        m=ts>=14
        c=dict(id=name,analysis_thresholds=dict(tip_m=.005,tracking_rad=.010,effort_fraction=.05,sustain_s=.10),
            probe_observed=bool(m.any()),comparison_end_s=float(ts[-1]),
            nominal_initial_pose_matched=rows[name]['source']['initial_pose_sha256']==rows['standing_v61_E5_nowall_control']['source']['initial_pose_sha256'],
            protocol_matched=rows[name]['source']['protocol_sha256']==rows['standing_v61_E5_nowall_control']['source']['protocol_sha256'],
            interpretation='One run per condition, all wall trials censored by protection; exploratory response only, not passage certification or proof of general discriminability.')
        if m.any():
            diff=abs(z['tip'][:n,:,0]-base['z']['tip'][:n,:,0]);ediff=abs(d['tracking'][:n]-base['tracking'][:n]);fdiff=abs(d['effort'][:n]-base['effort'][:n])
            c['probe_onset_difference_each_m']=diff[np.flatnonzero(m)[0]].tolist()
            c['first_sustained_divergence_after_probe_s']={k:[first_sustained(ts[m]-14,values[m,h]>threshold) for h in range(2)] for k,values,threshold in [('tip',diff,.005),('tracking',ediff,.010),('effort',fdiff,.05)]}
            c['preprobe_root_difference_m']=(z['root'][np.flatnonzero(m)[0],:3]-base['z']['root'][np.flatnonzero(m)[0],:3]).tolist()
            pre=ts<14
            c['preprobe_max_native_q_difference_rad']=float(np.max(abs(d['q'][:n][pre]-base['q'][:n][pre])))
            c['preprobe_max_native_q_cmd_difference_rad']=float(np.max(abs(d['cmd'][:n][pre]-base['cmd'][:n][pre])))
        comparisons.append(c)
    for i in range(3):
        for h in range(2):
            axes[i,h].set(xlabel='Time from scheduled probe onset (s)',ylabel=['Fixed-tip depth from initial cloth plane (m)','Arm motor tracking RMS (rad)','Effort proxy / original limit'][i],title=['Left','Right'][h]);axes[i,h].grid(alpha=.3);axes[i,h].legend(fontsize=8)
    fig.suptitle('Controlled initial stance: actual hidden-wall records stop at technical guard; no inferred late samples')
    fig.savefig(REPORT/'HIDDEN_WALL_RESPONSE_REVISION_V62.png',dpi=140);plt.close(fig)
    return clean(comparisons)


def main():
    REPORT.mkdir(exist_ok=True,parents=True); rows={};cache={};starts=[]
    for run in sorted((OUT/'queue').iterdir()):
        if not run.is_dir() or not run.name.startswith(PREFIXES):continue
        if not (run/'run_config.json').exists():continue
        entry=dict(id=run.name,run_config_sha256=sha(run/'run_config.json'),native_physics_steps=0)
        if (run/'summary.json').exists():entry['native_physics_steps']=read(run/'summary.json')['native_physics_steps']
        entry['classification']='PHYSICS_STEPPED' if entry['native_physics_steps'] else 'PRESTEP_FAILURE'
        if (run/'standing_trace.npz').exists():
            row,c=physics(run);rows[run.name]=row;cache[run.name]=c
        starts.append(entry)
    if not all(f'standing_v61_E5_wall{g:02d}' in rows for g in (2,4,6,8)):raise RuntimeError('FINITE_ACTUAL_QUEUE_NOT_FINISHED')
    comparisons=figures(cache, rows)
    vision=rgbd(OUT/'queue/standing_v58_E3_rgbd_tracked_dock')
    oldhash=read(OUT/'continuation_v19_initial_state.json')['dirty_scene_sha256']
    preserved={p:sha(p)==digest for p,digest in oldhash.items()}
    manifests={str(f):dict(sha256=sha(f),source_snapshot=read(f)['source_snapshot'],all_snapshot_sha256_valid=all(sha(ROOT/p)==v for p,v in read(f)['sources'].items())) for f in sorted(OUT.glob('skill_queue_v6[012].json'))}
    budget=read(OUT/'budget_ledger.json');checkpoint=read(OUT/'PROGRESS_CHECKPOINT.json')
    cumulative=len(list(OUT.rglob('run_config.json')))+len(list(OUT.glob('render_baseline_*.log')))
    payload=dict(schema='SIM5090_STANDING_FINAL_REVISION_ACTUAL_V62',utc=datetime.now(timezone.utc).isoformat(),
        starts=starts,counts=dict(new_process_attempts=len(starts),real_physics_runs=sum(s['native_physics_steps']>0 for s in starts),
            zero_step_failures=sum(s['native_physics_steps']==0 for s in starts),actual_native_physics_steps=sum(s['native_physics_steps'] for s in starts),
            motion_program_completions=sum(r['motion_program_complete'] for r in rows.values()),new_PPO_updates=0),
        rows=rows,hidden_wall_comparisons=comparisons,rgbd=vision,source_manifests=manifests,
        all_raw_chunk_sha256_valid=all(c['verified'] for r in rows.values() for c in r['source']['chunks'].values()),
        original_dirty_scene_hashes_preserved=preserved,actor_onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),
        cumulative_charged_attempts=cumulative,budget_ceiling=budget['events'][-1]['new_total_native_invocations'],
        budget_ledger_sha256=sha(OUT/'budget_ledger.json'),queue_checkpoint=dict(
            source_path=str(OUT/'PROGRESS_CHECKPOINT.json'),source_sha256=sha(OUT/'PROGRESS_CHECKPOINT.json'),
            current={k:checkpoint.get(k) for k in ('status','pid','heartbeat_utc','current_job','child_pid','remaining_jobs','research_complete','supervised_acquisition_paused','queue_schema')},
            completed_records_including_prior_history=len(checkpoint['completed']),
            revision_dispositions=[c for c in checkpoint['completed'] if c['id'].startswith(PREFIXES)]),
        stage1_certified=False,stage2_contact_training_enabled=False,formal_supervised_acquisition_enabled=False,
        representative_videos=4,video_quota=8,
        residual_technical_blocks=['Autonomous dock guard before brake','Rigid and mirrored curtain safe STOP/retract unproved',
            '2cm wall initialization transient','6/8cm cloth-envelope overlap unknown','12-15cm bilateral actual tip workspace unproved'])
    write(REPORT/'STANDING_FINAL_REVISION_RESULTS_V62.json',clean(payload))
    postrun=dict(schema='SIM5090_POSTRUN_PERCEPTION_FIX_V63',parent_actual_snapshot='queue_sources_v62',
        additional_native_calls=0,additional_PPO_updates=0,native_actuation_validated=False,
        purpose='Restrict depth tracking to the last real DINO/SAM target region; correct frame-age metadata; reject controlled initialization whose native envelope lacks10mm clearance to the actual rigid front.',
        source_sha256={str(ROOT/'scripts/round4070_g'/name):sha(ROOT/'scripts/round4070_g'/name) for name in (
            'sim5090_standing_surface.py','sim5090_standing_probe.py','sim5090_rgbd_validation.py')},
        actual_old_snapshots_unchanged=True,not_automatically_added_to_native_queue=True)
    if (REPORT/'RGBD_ROI_REPLAY_V63.json').exists():
        roi=read(REPORT/'RGBD_ROI_REPLAY_V63.json');postrun['retained_frame_ROI_replay']=dict(valid=roi['valid_subsequent_frames'],total=roi['subsequent_frames'],sha256=sha(REPORT/'RGBD_ROI_REPLAY_V63.json'))
    write(REPORT/'STANDING_POSTRUN_FIX_STATUS_V63.json',postrun)
    reconciliation=dict(schema='SIM5090_STANDING_REVISION_BUDGET_RECONCILIATION_V62',
        owner_window=dict(previous_charged=131,new_native_cap=24,conditional_repair_reserve=8,final_ceiling=163),
        actually_charged=cumulative,new_charged=cumulative-131,remaining=163-cumulative,
        actual_physics_runs=payload['counts']['real_physics_runs'],zero_step_failures=payload['counts']['zero_step_failures'],
        errors_preserved=['V57 passed literal checkpoint=None to CLI:15 zero-step failures',
            'V58 empty asset initializer accessed missing asset:3 zero-step failures',
            'Ledger event41 auto-append first recorded161, followed by corrective event42 cap155; non-monotonic event remains visible, not rewritten or reset. Final actual total is163.'],
        new_PPO_updates=0,cumulative_PPO_updates=1418,PPO_ceiling=1472,
        historical_ledger_sha256=sha(OUT/'budget_ledger.json'),events=budget['events'][-7:])
    write(REPORT/'STANDING_BUDGET_RECONCILIATION_V62.json',reconciliation)
    lines=['# 站立式双手探测最终修订：真实执行结果', '',
        f"数据快照：{payload['utc']}。基于原本地提交 ebdbe79；原 FALCON、0.77 m绝对高度命令；新增PPO更新0。",'',
        '**Stage 1尚未通过，研究未完成。** 本轮有14次真实步进运行、41,431个200Hz物理步；另有18次零物理步启动故障。3次完成动作程序（两个空场和一个普通无墙帘幕），不等于3项完整能力认证。自主停靠、刚板安全停止撤回、左右不对称重复稳定性仍未闭合。', '',
        '## 真实工作空间与站位', '',
        '|匹配空场|左/右固定前端实际行程|骨盆X变化|骨盆Z变化|', '|---|---|---|---|']
    for name,label in [('standing_v60_E1_baseline_empty','旧初姿'),('standing_v60_E1_flexed_empty','增加弯肘余量')]:
        m=rows[name]['phase_metrics']['extend'];dx=m['fixed_tip_delta_x_each_m'];pelvis=m['pelvis_delta_m']
        lines.append(f'|{label}|{dx[0]*100:.2f}/{dx[1]*100:.2f} cm|{pelvis[0]*100:.2f} cm|{pelvis[2]*1000:+.2f} mm|')
    lines += ['', '新初姿通过合法FK把参考掌心设置为约[0.34,±0.20,0.34]m，初始肘角约0.683rad，保持原最终参考。实测增益仅0.85/1.23cm；**没有证明双侧12–15cm工作空间**。两次空场探测期间实际骨盆均值约0.750m，命令为0.77m；小幅后移和抬高可接受，没有为精确0.77m训练。', '',
        '受控帘幕站位从新空场13.5s真实记录提取，保存q/qdot/q_cmd、根姿态和速度的来源哈希。运行仍保留原reset的±0.002rad关节扰动，不能说运行状态与来源逐字节相同。初始化历史采用首帧重复5次，不是完整恢复原控制历史。来源当时高度命令0.77m，新程序又从0.75m开始并在6s后缓升，这仍是待修正的初始化命令不一致，不能排除其对早期瞬态的影响。', '',
        '新站位相对初始布面左/右固定前端间隙约1.55/7.39cm。记录根朝向及实际手部几何造成两侧世界X间隙不等；左腕是限制非手部包络，而不是膝盖。普通无墙前伸期间，膝盖距初始平面最小约24.2cm，非手部约1.89cm；右手领先非手部包络最小仅约4mm（10Hz审计）。因此不能宣称双侧都有充足碰撞裕量。', '',
        '普通无墙帘幕完整试验：固定前端实际前进11.27/12.62cm，最大初始平面后深度10.01/5.26cm，骨盆后移1.02cm、抬高2.63mm。右侧仍未覆盖8–10cm深度。撤回后手部间距约39.8cm，末3s骨盆漂移不足1mm。布料节点相对探测前最大运动约12.25cm，原生布料保护检查7004次无失败；有真实形变及同步机器人响应，但粗网格最近节点距离不是精确接触证明，也没有全身通行标签。', '',
        '[工作空间实测曲线](STANDING_WORKSPACE_REVISION_V62.png)。空场虚拟平面不代表障碍接触，受控站位全部标记CONTROLLED_INITIAL_STANCE，未冒充RGB-D自主停靠。', '',
        '## RGB-D：源级修复有效，停靠仍未通过', '',
        '已删除额外speed×墙钟image_age：当前间隙只经编码器/IMU里程计传播一次；停止阈值由未来制动、未来控制延迟、不确定性及目标间隙组成。同步暂停推理不虚构物理位移。旧保存帧的反事实复算保留显式速度假设，不能当作新制动成功。真实STOP—停稳配对没有新增成功区间，不能用期望步速代替实际制动位移。', '',
        f"实际机载采集{vision['frames']}帧：DINO/SAM定位1次、局部深度跟踪179次，当前正面有效179/180。暖态处理延迟中位{vision['warm_processing_median_s']*1000:.1f}ms，P95 {vision['warm_processing_p95_s']*1000:.1f}ms；实际墙钟更新{vision['observed_wall_fps']:.2f}Hz；物理采样间隔中位{vision['physical_image_interval_median_s']:.3f}s。独立深度平面误差中位{vision['depth_world_plane_abs_error_median_m']*1000:.2f}mm仅是本机理想仿真评价，不代表真实视觉精度。", '',
        '但该次在17.305s接近阶段触发表面速度保护，尚未进入BRAKE。左/右表面世界X绝对速度峰0.317/0.248m/s，左手合速度0.353m/s；原X上限0.20未变。最后决策当前间隙15.412cm，停止阈值15.102cm，下一步已被保护截断；0.22m/s普通行走指令和手部旋转/步态速度在15cm近场区的兼容性尚未解决。不能把它报告为停靠距离已解决，也没有本次真实制动距离或停稳后剩余行程。', '',
        '实际V62前的跟踪器只用平面残差，尚未限制在目标区域。队列结束后已补目标3D可见区域约束，保留自体像素排除、退化重定位及0.30s有效期；在原180张真实帧上，初始化后179/179张可离线跟踪。此V63修改**没有新Native动作复验**。帧龄元数据也已区分采集间隔与物理帧龄；旧记录不改写。本次在线删除自体像素数为0，不能据此证明严重遮挡时过滤有效。', '',
        '[延迟复算](RGBD_DELAY_RECOMPUTE_V60.json)、[真实保存帧ROI复验](RGBD_ROI_REPLAY_V63.json)、[未执行源修订状态](STANDING_POSTRUN_FIX_STATUS_V63.json)。Fabric相机XForm读回存在旧值，编码器躯干FK误差约10⁻⁸m级；不把旧XForm误差当成外参已经失败或已通过硬件认证。', '',
        '## 刚板与不对称条件：失败位置和具体问题', '',
        '旧四个失败窗口已核对原始SHA256，并按实际关节名称对齐。旧v44左固定/刚板发生在extend，v53刚板和v54左固定发生在retract。0.5s窗口中，旧刚板左臂tracking峰约0.232rad、旧撤回约0.209rad；撤回时参考步变已经很小，但Actor/PD及手部旋转仍可产生瞬态。旧记录没有触发后样本和完整原生表面速度，有限差分未复现每个保护峰，不能伪称已确定唯一因果或认定求解器错误。此前派生绘图的关节排列方向有误，本轮按名称修正分析；原控制映射和原始证据均不改。', '',
        '本轮实际控制修订：上肢PD目标slew从1.0降到0.25rad/s；已有手部参考0.15rad/s保持不变；受阻侧冻结自己的参考，另一侧可继续；双侧受阻才整体保持0.20s并连续撤回。关节、力矩、0.20m/s世界X、0.50m/s合速度及5mm检查均不放宽。', '',
        '|新试验|实际终止时刻/阶段|结果|', '|---|---|---|']
    for name in ['standing_v61_E4_rigid','standing_v61_E4_left_fixed','standing_v61_E4_right_fixed']:
        r=rows[name];f=r['failure_exact'];lines.append(f"|{name}|{f.get('time_s')}s / {f.get('phase')}|{r['physical_error']}|")
    lines += ['', '刚板的实际USD前表面是0.70m，初始化却按0.72m布面检查。来源几何加0.46m站位使左手初始超出板面约4.4mm；这次刚板结果是初始化无效，不是可靠受阻撤回试验。队列结束后的V63源码已加入实际障碍前表面间隙检查（要求有原生包络来源且至少10mm），会拒绝这次错误初始化；0.49m站位的计算间隙约25.6mm只是离线候选，未开展Native复验。不能把布面合同当刚板合同。左右固定帘幕的自重下垂及接触动力学也明显不同；本轮左固定仍在extend触发X速度0.2046m/s，右固定在0.67s初始化稳定阶段触发左手表面X速度0.2338m/s，尚未进入正式探测。', '',
        '原生v+ω×r分解确认表面速度并非掌心或link速度的同义词：右固定失败左link X约−0.0900m/s，加旋转贡献−0.1438后为−0.2338；2cm墙失败约−0.0785加−0.1248为−0.2032。4cm墙前伸失败约+0.1369加+0.0679为+0.2048。0.20上限继续有效，没有用较低的中心速度抹去越界。', '',
        '因此：普通帘幕及空场程序通过，刚板/两种不对称条件的安全停止撤回仍未证明；3N/0.5N镜像及重复验证本轮未完成。没有据此要求追加PPO，也没有使用checkpoint192。', '',
        '[旧失败窗口曲线](STANDING_FAILURE_WINDOWS_V60.png)、[窗口原始数值及限制](STANDING_FAILURE_WINDOWS_V60.json)、[真实USD复核](STANDING_SAVED_USD_AUDIT_V62.json)。', '',
        '## 隐藏墙：首次匹配物理证据', '',
        '外层布料、拓扑、初始状态来源、参考、seed7130及主求解器配置匹配。4/6/8cm和无墙在探测开始时q、q_cmd及根状态实际相同，探测前也没有观测到差异；墙距未作为动作输入。2cm条件自初始化即分化并提前失败，不纳入有效机制比较。', '',
        '|条件|实际步数|保护终止|左/右已观察最大前端深度|左手位移相对无墙首次持续分化|', '|---|---:|---|---|---|']
    for name in ['standing_v61_E5_nowall_control',*[f'standing_v61_E5_wall{g:02d}' for g in (2,4,6,8)]]:
        r=rows[name];m=r['phase_metrics'].get('extend');depth='未进入探测' if m is None else '/'.join(f'{v*100:.2f}' for v in m['fixed_tip_max_depth_from_nominal_plane_each_m'])+' cm'
        comp=next((c for c in comparisons if c['id']==name),{});div=comp.get('first_sustained_divergence_after_probe_s',{}).get('tip',[None])[0]
        lines.append(f"|{name.split('_E5_')[-1]}|{r['native_physics_steps']}|{r['physical_error'] or '完整前伸/撤回，无保护错误'}|{depth}|{'—' if div is None else f'{div:.3f}s'}|")
    lines += ['', '上表分化是事后描述：固定5mm位移差持续0.10s，不是训练分类器或预注册检验。4/6/8cm左tracking差异约1.525/2.205/2.925s开始；单组数据已显示墙对合法本体反馈有影响，**不等于可重复可泛化的通行判别结果**。8cm并非完全无影响：左手已到8.00cm并出现误差；右手只到3.42cm，不能声称右侧直接探测到8cm墙。', '',
        '2cm在0.015s速度保护停止，尚无布料10Hz记录。6/8cm在17.690/19.100s由OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN停止，内包络证据约5.006/5.187mm。这是未能排除超容差穿透的保守几何结果，不是已证明深穿透，也不能删去保护继续或改成BLOCKED。6cm发生在hold，8cm已开始retract，安全卸载仍需修复。所有墙条件均有删失，没有补齐失败后的曲线，也没有生成监督标签。', '',
        '4cm位移分化时effort还未达到本轮描述阈值，不能说仅靠effort即可判断。身体零运动指令去除了主动步态，但接触导致骨盆前移约1.76/3.91/3.12cm；没有站立—行走的匹配频谱实验，尚不能定量声称周期干扰已减少。', '',
        '[无墙与4/6/8cm真实响应曲线](HIDDEN_WALL_RESPONSE_REVISION_V62.png)。当前只支持继续有限机制验证，尚不足以冻结R1–R3的数据执行器。', '',
        '## 逐运行与资源、证据', '',
        '|真实步进运行|步数|状态|', '|---|---:|---|']
    for r in rows.values():lines.append(f"|{r['id']}|{r['native_physics_steps']}|{r['physical_error'] or r['classification']}|")
    lines += ['', '32次新增计费尝试中，V57错误地把checkpoint=None序列化为字符串，造成15次零步故障；修复后V58空场初始化访问缺失asset又造成3次零步故障。均为本次实现失误，全部日志和账目保留，不能算真实物理实验。其余14次共41,431步，含3次仅1/1/2步的初始化物理失败。它们也不能算有效技能试验。', '',
        '32次额度已全部使用：累计163/163（原131保留），PPO仍1418/1472，剩54未使用。登记工具曾先自动生成161上限事件，后追加155纠正事件；这个非单调登记错误原样保留并单独对账，不静默改历史、不重新给失败调用发额度。**没有超过负责人24+8的本轮上限，也没有自动扩预算。**', '',
        '真实物理运行GPU峰约12370MiB、RSS峰7780MiB；最低可用RAM约25939MiB、磁盘约875.1GiB。单Kit、GPU24GiB/RSS36GiB及其他原资源保护未放宽。新失败均按分支隔离；本轮没有再次SIGSEGV，不代表历史崩溃根因已解决。', '',
        '14次原始200Hz记录分块SHA256全部匹配，来源快照V60–V62全部匹配，原56个dirty场景文件SHA全部保持，冻结ONNX仍为8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0。旧trial/模型和已有未提交改动均未纳入本次提交。原预算之外没有正式数据采集或学习算法训练。早期runner仍更新过全局派生LIVE_STATUS_ZH.md和BASELINE_VS_ADAPTATION.csv，之后已改为带版本的路径；没有介入前快照，不能声称这两个既有未跟踪派生文件的原字节保持。这些文件现状保留、未纳入提交，也不作为冻结证据。', '',
        '[完整实际结果与原始路径/哈希](STANDING_FINAL_REVISION_RESULTS_V62.json)、[预算对账](STANDING_BUDGET_RECONCILIATION_V62.json)。只读USD重开使用本机USD库，不启动Kit或PhysX；远程装饰地面及已有相机/IMU视觉引用的组合警告另存，不能当成所有资产完整离线可重开的证明。', '',
        '## 当前队列与准确恢复', '',
        f"服务已正常结束，状态`{checkpoint['status']}`；最后心跳{checkpoint['heartbeat_utc']}。活动PID无，checkpoint中保留的历史PID不是活进程；remaining_jobs=[]；research_complete=false。", '',
        '当前不存在可直接续跑的新物理任务：所有已登记ID已处置、额度耗尽。重新启动原服务会跳过这些ID，不会重做旧失败或产生新试验。下一次只需针对实际前表面和初始化命令一致性、正常接近与近场速度区间兼容、接触卸载三个具体问题建立有界新ID及对应增量预算；不是补签名或重建研究计划。最少先做匹配空场/刚板启动，再复验一次RGB-D制动，随后才补2cm及不对称。', '',
        '```bash', 'cd /home/ivy/curtein/round4070-g-5090',
        "python -c \"import json; s=json.load(open('outputs/round4070_comprehensive_traversability/sim5090_skills_v1/PROGRESS_CHECKPOINT.json')); print({k:s.get(k) for k in ['status','heartbeat_utc','current_job','remaining_jobs','research_complete']})\"",
        'systemctl --user status sim5090-falcon-skills.service --no-pager',
        '# 只有新增独立ID和合法增量预算登记后，才会有新的物理工作：',
        'systemctl --user start sim5090-falcon-skills.service',
        '# 离线重现报告（不会启动Kit）：',
        'PYTHONPATH=scripts/round4070_g:. /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/report_sim5090_standing_revision.py', '```', '',
        '代表视频仍4/8；没有新的“完整接近—停靠—探测—撤回”成功episode，本轮未新增MP4。原视频及失败诊断不改写、不拼成假成功。Stage2开帘PPO和正式56场景监督队列仍暂停；当前不需要行政审批，阻塞是具体技术问题及已耗尽的本轮有限调用预算。保存本地scoped commit，不push。', '']
    (REPORT/'STANDING_FINAL_REVISION_RESULTS_ZH.md').write_text('\n'.join(lines))
    print(json.dumps(payload['counts'],ensure_ascii=False)); print('hashes',payload['all_raw_chunk_sha256_valid'],all(preserved.values()),'charged',cumulative)
    return payload


if __name__=='__main__':main()

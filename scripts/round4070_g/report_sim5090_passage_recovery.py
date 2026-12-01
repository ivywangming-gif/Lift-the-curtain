"""Derived report of actual V34–V37 runs; never changes raw trials or labels."""
import json,datetime,subprocess
from pathlib import Path
import numpy as np
from run_sim5090_ordinary_skills_queue import ROOT,OUT,read,write,sha
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def episodes():
    records=[]
    for d in sorted((OUT/'ordinary_skills_queue').iterdir()):
        if not d.name.startswith(('ordinary_v34','ordinary_v35','ordinary_v37')) or not (d/'ordinary_skill_result.json').exists():continue
        r=read(d/'ordinary_skill_result.json');trace=np.load(d/'standing_trace.npz');t=trace['time_s'];root=trace['root'];phase=trace['phase'];cfg=read(d/'run_config.json');p=read(cfg['standing_protocol']);navigation=read(d/'feedback_navigation.json');rec=navigation['records'];active=np.isin(phase,['normal_pass_advance','normal_brake']);last=t>t[-1]-2
        qw,qx,qy,qz=root[:,3:7].T;yaw=np.unwrap(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
        dt=np.diff(t);velocity=np.diff(root[:,:2],axis=0)/dt[:,None]
        rawindex=read(d/'proprio_200hz/index.json');count=sum(x['samples']for x in rawindex['chunks']);hashes=all(sha(x['path'])==x['sha256']for x in rawindex['chunks'])
        native=read(d/'native_contact_audit.json');fb=r['feedback_v34'];wall_contacts=fb.get('native_sidewall_contact_points');side_audit=read(d/'independent_sidewall_surface_audit.json')if(d/'independent_sidewall_surface_audit.json').exists()else None
        cloth=np.load(d/'cloth_states.npz');ct=cloth['time'];cp=cloth['positions'];idx=np.argmin(abs(ct-13.8));clothx=float(np.max(abs(cp[:,:,0]-cp[idx,:,0])))
        cloth_interval_speed=np.linalg.norm(np.diff(cp,axis=0),axis=2).max(axis=1)/np.diff(ct)
        cloth_peak_index=int(np.argmax(cloth_interval_speed)) if len(cloth_interval_speed) else 0
        standing_result=read(d/'standing_result.json')
        failure_sample=standing_result.get('failure_sample') or {}
        failure_time=failure_sample.get('time_s')
        nearest_failure_interval=None
        if failure_time is not None and len(cloth_interval_speed):
            nearest_failure_interval=int(np.argmin(abs((ct[:-1]+ct[1:])/2-failure_time)))
        init_nodes=cp[0];initial_wall_interior_nodes=int(np.sum((abs(init_nodes[:,0]-.72)<.08-1e-6)&(abs(init_nodes[:,1])>.6+1e-6)&(init_nodes[:,2]>0)&(init_nodes[:,2]<2.1)))
        failure=r['physical_error']or r['technical_error']or next((f.get('technical_failure')for f in r['failures']if f.get('technical_failure')),None)
        conservative=fb.get('min_wall_aabb_clearance_m');cleanwall=conservative is not None and conservative>.005 and wall_contacts==0
        if side_audit is not None:cleanwall=bool(side_audit['certified_no_geometric_contact'] and side_audit['minimum_refined_clearance_m']>.005)
        complete=bool(r['phase']=='complete' and not failure and r['full_body_passage_records'] and cleanwall)
        row=dict(episode=d.name,scene='knee'if cfg.get('scene_config')and 'knee'in cfg['scene_config']else'long',side=p['passage_side'],physics_steps=r['native_steps'],physics_s=float(t[-1]),phase=r['phase'],failure=failure,raw_acceptance=r['acceptance'],all_body_clearance_observed=bool(r['full_body_passage_records']),full_body_events=r['full_body_passage_records'],clean_wall_passage=complete,wall_conservative_min_m=conservative,wall_refined_audit=side_audit['minimum_refined_clearance_m']if side_audit else fb.get('minimum_refined_wall_clearance_m'),wall_native_contacts=wall_contacts,wall_contact_certification='POSITIVE_CONSERVATIVE_GAP_AND_ZERO_NATIVE_CONTACTS'if cleanwall else'NOT_CERTIFIED',actual_x_final_m=float(root[-1,0]),actual_y_final_m=float(root[-1,1]),actual_y_max_abs_m=float(abs(root[active,1]).max())if active.any()else None,actual_lateral_rms_m=float(np.sqrt(np.mean(root[active,1]**2)))if active.any()else None,actual_yaw_rms_rad=float(np.sqrt(np.mean(yaw[active]**2)))if active.any()else None,final_2s_net_displacement_m=float(np.linalg.norm(root[last][-1,:2]-root[last][0,:2])),final_2s_xy_range_m=np.ptp(root[last,:2],axis=0).tolist(),final_2s_yaw_change_rad=float(yaw[last][-1]-yaw[last][0]),max_tilt_gravity_xy=float(trace['tilt'].max()),native_speed_position_difference_p95_mps=float(np.percentile(np.linalg.norm(velocity,axis=1),95)),cloth_max_normal_deformation_since_pre_walk_m=clothx,cloth_sampled_10hz_max_interval_speed_mps=float(cloth_interval_speed.max())if len(cloth_interval_speed)else None,cloth_sampled_speed_peak_interval_s=[float(ct[cloth_peak_index]),float(ct[cloth_peak_index+1])]if len(cloth_interval_speed)else None,failure_time_s=failure_time,cloth_sampled_speed_near_failure_mps=float(cloth_interval_speed[nearest_failure_interval])if nearest_failure_interval is not None else None,cloth_sampled_interval_near_failure_s=[float(ct[nearest_failure_interval]),float(ct[nearest_failure_interval+1])]if nearest_failure_interval is not None else None,cloth_speed_interpretation='100ms saved-position difference is only a sampled interval average; it cannot exclude a >5m/s instantaneous 200Hz event and is not substituted for the native cloth guard.',initial_recorded_wall_interior_cloth_nodes=initial_wall_interior_nodes,initial_recorded_cloth_time_s=float(ct[0]),raw_samples=count,raw_hashes_verified=hashes,raw_samples_equal_actual_steps=count==r['native_steps'],raw200hz_unfiltered=True,visual_map_updates=len(navigation.get('map_history',[])),side_reached=bool(fb['side_reached']),source=str(d),hashes={n:sha(d/n)for n in ['ordinary_skill_result.json','native_states.npz','cloth_states.npz','standing_trace.npz','run_config.json','feedback_navigation.json']})
        # Passage's requested centerline from measured geometry, not native truth.
        # Actual y/yaw are retrospective world-axis metrics; right target differs.
        records.append(row)
    return records

def main():
    rows=episodes();cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json');vcp=read(OUT/'ORDINARY_VIDEO_DELIVERY_CHECKPOINT.json');request=read(OUT/'ordinary_video_request_12_15_v37.json')
    videos=[]
    for spec in request['videos']:
        target=OUT/'videos'/spec['filename'];evidence=target.with_suffix('.json');e=read(evidence)if evidence.exists()else{}
        videos.append(dict(**spec,path=str(target),verified=bool(target.exists()and e.get('status')=='VERIFIED'and e.get('mp4_sha256')==sha(target)),evidence=e))
    provenance=read(REP/'ORDINARY_SKILLS_PROVENANCE.json')['preexisting_scene_files_sha256'];changes=[k for k,v in provenance.items()if sha(ROOT/k if not Path(k).is_absolute()else Path(k))!=v]
    onnx=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx')
    status=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),episodes=rows,videos=videos,actual_native_invocations=len(rows),actual_physics_steps=sum(r['physics_steps']for r in rows),new_PPO_updates=0,remaining_jobs=cp.get('remaining_jobs'),current_job=cp.get('current_job'),queue_status=cp['status'],video_status=vcp['status'],original56_changed_since_handoff=changes,original_onnx_sha256=onnx,research_complete=False)
    write(REP/'PASSAGE_RECOVERY_ACTUAL_RESULTS_V37.json',status)
    def table(records):
        text='| episode | 秒 | 全身越过 | 墙距下界 cm | 最终验收 | 停止原因 |\n|---|---:|---|---:|---|---|\n'
        for r in records:
            wall='—' if r['wall_conservative_min_m'] is None else f"{100*r['wall_conservative_min_m']:.2f}"
            text+=f"| {r['episode']} | {r['physics_s']:.2f} | {'是'if r['all_body_clearance_observed']else'否'} | {wall} | {'通过'if r['clean_wall_passage']else'未通过/未认证'} | {r['failure']or'程序完成'} |\n"
        return text
    text=f'''# 普通帘幕通行恢复：真实结果与限制

更新时间：{status['updated_utc']}。仅仿真基础执行器；NO TRAVERSABILITY MODEL。本轮新增 PPO 更新 **0**，未恢复上肢残差 pilot、正式监督采集或任何 R1–R3/M0–M6 训练。

已保存 {len(rows)} 次真实运行，共 {status['actual_physics_steps']} 物理步。全部原始失败及原门禁保留。四组新版代表试验各一个初值，尚不能据此宣称可靠成功率或冻结全部基础技能。

## 1. 四组实际结果

{table([r for r in rows if r['episode'].startswith('ordinary_v37')])}

完整旧/新配对及修复记录：

{table(rows)}

“全身越过”采用全部原生碰撞部件最小 X 越过原帘面 10cm、原宽度内、倾斜受限的持续审核；同一 episode 多次净空事件不是多次独立通行。最终验收还要求程序完成、无保护故障及墙距认证。早期两条靠右记录即使原始 acceptance=true，也因墙面复核未通过而不能算干净通行，原始结果不改写。

## 2. 早期成功配置与回退解释

已定位 `paired_confirm185_open_s1_recovery1/candidate_branches/right`：2764步、13.82s独立后续动作，全部碰撞部件越过，最终速度0.00355m/s、最大倾斜0.05244rad；独立审核文件标为 PASSABLE。原始 followup_result 仍为 LABEL_UNKNOWN，随后独立审核文件才准入，未篡改标签。

它使用相同冻结 ONNX、5个共同机器人 USD 资产层哈希一致；布料185kg/m³、0.38m平面、无侧墙，原生根位姿外部 P 控制。**通过阶段14维上肢参考全零，上肢 Actor 残差关闭**，不是探测时的弯肘参考。速度上限 vx=.16、vy=.12、yaw=.30；横向Kp1.5、对齐X Kp1.5、前进X Kp1、航向Kp1。旧通过并不是 RGB-D自主停靠的证明。本轮没有调用旧暂停队列，也没有把历史 episode 计为新成功；本轮保留用户指定的弯肘参考、250kg/m³原材与侧墙，属于新的能力恢复验证，未声称精确复现所有旧控制条件。

## 3. 附加手速门禁的真实影响

见 [门禁配对原始重算](MATCHED_HAND_SPEED_GATE_AUDIT_V34.json)。原门禁在19.57s终止；右手原生表面世界X速度0.28636m/s，总速度0.36385m/s，手部原生前沿仍距名义帘面14.90cm。它确实截断了尚未接触布料的正常行走。仅记录配置能继续越过，证明门禁是明确的技术阻塞之一。

不同运行的视觉分割与柔性数值轨迹并非逐步完全相同，JSON保留了共同前缀差异，不能把全部能力差异都归因于一个门禁。仅新已知普通帘幕通行协议把两项额外手速门禁改为诊断指标；原站立探测及所有旧协议不变。非有限、原生关节位置/速度/力矩、跌倒、倾斜、5mm刚性穿透、地面与布料门禁保留；新增近侧墙原生几何5mm净空停止。没有提高电机限速。

## 4. 当前反馈控制与修改

旧控制已有 `sim5090_ordinary_navigation.py`：航向PI(Kp=.8,Ki=.10,积分±.4,输出±.08)、RGBD横移误差、正常速度归一化及制动；没有统一全程前后/横向位置及速度反馈。关节PD不是外部身体位置控制。

新 `sim5090_ordinary_feedback.py::feedback_command`：同一控制器用于中央与靠右，Kxy=.9，前馈=.08m/s，有界速度误差增益=.15，Kyaw=1.2、角速度阻尼=.15；正常非零线速度范数.21–.25m/s，yaw±.2rad/s；50Hz控制，速度变化上限.04m/s/周期。目标与位置误差在重力对齐的里程计平面计算，再转换至机器人命令系，角度wrap。以实际估计距离/速度制动，不积分命令冒充距离。二秒本体稳定时间窗评价到位，不要求每个平衡振荡采样都静止。

`sim5090_feedback_odometry.py` 修正足部FK未去除roll/pitch引起的积分误差；RGBD/FK映射使用相同重力坐标。现有DINO在新增侧墙下误选侧墙，已保留失败帧；采用外部指定中央方向的纯图像SAM点提示，合法深度及自体排除，不能称为无先验的通用帘幕识别。当前可见帘面>45cm时实时更新位置/航向目标，临近接触后使用已观测地图及有限本体里程计。两侧墙深度点也限制候选身体位置，不读取真墙位。

见 [同一历史的里程计重算](FOOT_GRAVITY_ALIGNMENT_REPLAY_AUDIT_V37.json)：在t14统一SE(2)评价坐标后，二维RMSE21.78→10.49cm、横向11.72→6.75cm。未对齐数值33.33→23.19cm混合了绝对参考系漂移；两类数值均保留。**这只是离线估计改善，不是在线控制收益。** 新旧真实轨迹、速度、横向/航向误差、停止位移在结果JSON逐条列出；单初值描述性比较不等于统计显著或可靠性验证。

## 5. 场景与真实物理安全

新增膝高帘下摆由已记录站姿q/root及机器人URDF膝部FK确定，约0.33410m，顶部2.02m、宽1.2m、25×28网格，名义面积2.02308m²，总质量1.01154kg；面密度、摩擦、阻尼、原生碰撞及顶部固定保留。原长帘和原56矩阵未替换。左右固定墙内沿±0.60m，高2.10m，厚0.16m，真实可见且可碰撞，不增加布料侧边attachment。

逐条初始已记录布料节点/墙体内域检查及原始时间戳在结果JSON中。负AABB净空只意味着保守包围体重叠；原生凸体裁剪复核发现旧膝高靠右最小约−1.535微米，属于贴墙/数值接触边界，不能宣称无墙接触，亦不能说是2cm真实穿透。新版记录原生墙接触并在5mm保守净空处停止受影响运行。

三条 V37 布料保护停止都发生在已记录全身越过事件之后。原生保护是 200Hz 节点速度、邻边伸展与attachment漂移的复合门禁；失败快照没有把三项分解成逐项触发值。100ms cloth-position存档的相邻帧速度只能作诊断：见结果JSON的 `cloth_sampled_speed_near_failure_mps`，它是区间平均，无法排除瞬时超过5m/s，故没有降低门禁或把事件归为求解器误报。膝高两条原生失败快照对比首次保存节点，重构的网格相邻边最大伸长约1.072倍、顶部漂移约0.03mm；参考是0.1s首次存档而非原生初始化rest，不能据此否定速度门禁。触发节点速度缺少更密集原始记录，是后续根因复验的具体缺口。

右踝事件详见 [原生关节限制审核](RIGHT_ANKLE_NATIVE_LIMIT_AUDIT_V34.json)。[Unitree官方URDF](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/resources/robots/g1_description/g1_29dof_rev_1_0.urdf) 踝roll限制37rad/s、50Nm；事件原生38.53784，5ms位置差分13.95098，PhysX读回33.3。差分是区间平均而原生速度为求解器状态，不能仅凭差异判为读取错误。没有足部力记录，不编造接触解释；原37保护及失败记录保留。隔离checkpoint192和失败pilot，不继续PPO。

## 6. 四个真实视频

10Hz真实同步历史保持10fps，不插帧冒充30Hz新观测；输出1920×1080，侧面跟随主画面、斜前/交互近景、实际机载RGBD及保存目标叠加。每条独立连续episode，无跨试验拼接，无重新随机布料。索引状态如下：

'''
    for v in videos:text+=f"- [{'已验证'if v['verified']else'未完成'}：{v['filename']}]({v['path']}) — `{v['episode']}`\n"
    text+=f'''
详细帧数、时长、解码及逐视角黑帧检查见视频同名JSON和 [视频索引](PASSAGE_VIDEO_INDEX_12_15.md)。视频中的结果为事后物理评价，没有使用通行性模型。

## 7. 当前状态、尚缺证据与恢复

物理队列：`{cp['status']}`；实际worker：`{cp.get('current_job')}`；剩余：`{cp.get('remaining_jobs')}`。视频服务：`{vcp['status']}`。空闲监督进程不计为正在做物理实验。

原56文件相对接手保存哈希变化：{len(changes)}；冻结ONNX：`{onnx}`。不push，不改原始trial/模型/启动账本，新增任务和资源预算只追加事件。

本轮不宣布基础能力全面完成。可靠性还需多个独立初值/物理参数复验；靠右若触发净空或其他保护，只隔离相应条件。不能根据一次中央通过判断靠右必然更流畅，也不能把技术停止写成BLOCKED。后续继续任务应来自这里已经实现的基础通行队列，而非通行监督学习或新网络。

恢复物理队列（保护锁和已完成ID，不重跑旧episode）：

```bash
systemctl --user start sim5090-ordinary-rolling.service
```

恢复四视频（已验证文件按SHA跳过）：

```bash
cd /home/ivy/curtein/round4070-g-5090
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_ordinary_video_delivery.py --request outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_video_request_12_15_v37.json
```

准确任务与源哈希以 `ordinary_skill_queue_v38.json` 及其后继版本为准，恢复时由现有滚动驱动选择最新已登记manifest；本报告不是重复启动命令。
'''
    (REP/'ORDINARY_PASSAGE_RECOVERY_RESULTS_20261201_ZH.md').write_text(text)
    index='# 实际通行视频12–15\n\n'
    for v in videos:
        e=v['evidence'];index+=f"- [{v['filename']}]({v['path']}) — {v['episode']}；verified={v['verified']}；{e.get('frames')}帧/{e.get('duration_s')}秒；black={e.get('black_frames')}；SHA256={e.get('mp4_sha256')}\n"
    (REP/'PASSAGE_VIDEO_INDEX_12_15.md').write_text(index)
    print('actual',len(rows),'native',status['actual_physics_steps'],'steps; verified videos',sum(v['verified']for v in videos),'queue',cp['status'])
if __name__=='__main__':main()

"""Refresh factual executor/video delivery report from actual immutable outcomes."""
import json,subprocess
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def main():
    latest=OUT/'ordinary_video_delivery_v5.json'
    request=read(latest if latest.exists() else OUT/'ordinary_video_delivery_v1.json');cp=read(OUT/'ORDINARY_SKILLS_CHECKPOINT.json')
    rows=[];videos=[]
    jobs=read(OUT/'ordinary_rolling_request_v28.json')['jobs']
    if (OUT/'ordinary_rolling_request_v30.json').exists():jobs+=read(OUT/'ordinary_rolling_request_v30.json')['jobs']
    if (OUT/'ordinary_rolling_request_v32.json').exists():jobs+=read(OUT/'ordinary_rolling_request_v32.json')['jobs']
    if (OUT/'ordinary_rolling_request_v33.json').exists():jobs+=read(OUT/'ordinary_rolling_request_v33.json')['jobs']
    disposed={r['id']:r for r in cp['completed']}
    for job in jobs:
        r=OUT/'ordinary_skills_queue'/job['id'];p=r/'ordinary_skill_result.json'
        if p.exists():
            result=read(p);summary=read(r/'summary.json');error=result.get('physical_error') or result.get('technical_error') or next((f.get('technical_failure')for f in result.get('failures',[])if f.get('technical_failure')),None)
            rows.append(dict(id=job['id'],status=summary['status'],error=error,phase=result['phase'],steps=result['native_steps'],depth_cm=[round(v*100,2)for v in (result.get('peak_depth_behind_initial_plane_m')or[])],acceptance=result['acceptance'],result_path=str(p),result_sha256=sha(p),summary_sha256=sha(r/'summary.json'),resource_peak=summary.get('resource_peak'),failure_events=read(r/'joint_failure_events.json')if(r/'joint_failure_events.json').exists()else[]))
        else:rows.append(dict(id=job['id'],status=disposed.get(job['id'],{}).get('status') or ('RUNNING'if cp.get('current_job')==job['id']else'NOT_YET_RUN')))
    for spec in request['videos']:
        p=OUT/'videos'/spec['filename'];proof=p.with_suffix('.json');e=read(proof)if proof.exists()else{}
        valid=p.exists() and e.get('status')=='VERIFIED' and e.get('mp4_sha256')==sha(p)
        spec=dict(spec)
        if valid:spec['episode']=Path(e['source']).name
        videos.append(dict(**spec,path=str(p),verified=valid,evidence=e if valid else None))
    units={}
    for name in ('sim5090-ordinary-rolling.service','sim5090-ordinary-video-delivery.service','sim5090-ordinary-supervision.service','sim5090-normal-gait-training.service'):
        p=subprocess.run(['systemctl','--user','show',name,'--property=ActiveState,SubState,MainPID'],capture_output=True,text=True);units[name]=dict(s.split('=',1)for s in p.stdout.splitlines()if'='in s)
    checkpoint=dict(schema='ORDINARY_EXECUTOR_OWNER_DELIVERY_V1',utc=now(),rows=rows,videos=videos,current_job=cp.get('current_job'),current_recorded_physics_steps=cp.get('native_physics_steps'),remaining_job_ids=cp.get('remaining_jobs'),services=units,research_complete=False,onnx_sha256=sha(ROOT/'external_inputs/falcon/g1_29dof.onnx'),no_new_PPO=True,no_formal_traversability_data=True)
    write(REP/'ORDINARY_EXECUTOR_DELIVERY_CHECKPOINT.json',checkpoint);write(OUT/'ORDINARY_EXECUTOR_DELIVERY_CHECKPOINT.json',checkpoint)
    lines=['# 普通帘幕执行器：本轮真实结果',f'更新时间：{checkpoint["utc"]}。研究尚未完成；实际通过与探测分别验收。','',
    '本轮采用冻结原始 FALCON，无新 PPO、无通行性判断模型、无正式监督标签。旧56场景、R1–R3/M0–M6和失败记录未改写。', '',
    '## 实际运行', '', '| Episode | 状态/停止原因 | 左/右探测深度cm | 完整回位 | 全身通过 |','|---|---|---|---|---|']
    for r in rows:
        a=r.get('acceptance',{});lines.append(f'| {r["id"]} | {r.get("error")or r["status"]} | {r.get("depth_cm",[])} | {a.get("full_return",False)} | {a.get("passage",False)} |')
    lines+=['','## 对负责人11项问题的回答','',
    '1. **自主停靠的工作空间**：V22初始指端间隙11.41/9.09cm，与受控成功11.79/10.25cm相近；这只支持初始几何可比较。V22未完成参考，不能据此认定工作空间下降。新版自主结果以本表为准，未验收的不能宣称已有完整10cm能力。',
    '2. **靠近是否改善**：视觉身体目标0.39→0.37m即向前2cm后，短帘实际完整探测由5.93/10.20cm变为8.57/13.86cm，并完成收手；这是单初值证据，不能宣称所有条件均改善。首个长帘+2cm运行因视觉重获取次数耗尽而终止，不能据此评价长帘深度。V32保持目标和路径、增加一次真实传感器重采集并保存视觉时效拒绝原因，结果见表。未执行+4cm，不宣称改善。受控初始化的10Hz保守非手部间隙下界约15.2cm、膝盖约19.5cm，不是制动过程认证。',
    '3. **V22截断原因**：72.715s右手表面速度0.202824m/s触发原绝对X保护，参考alpha约0.347、最后governor为0；惯性、Actor残差与全身运动仍存在。相同alpha0.347时受控/自主tracking RMS为0.0554/0.0892rad，Actor RMS为0.500/0.982，不能把两条不同动力状态的终点直接比较。前42s后退包含初始参考切换后的平衡漂移、原地步态及重复视觉朝向调整；原命令并无主动负X后退。本轮取消接近前重复定向步骤，保留失视觉制动。',
    '4. **速度来源和阶段**：0.20m/s X及0.50m/s总速是本项目近场门禁，掌心版本可追溯07e63d4，原生表面版本ebdbe79；不是硬件末端认证值。实际电机速度读回另见native_motor_limit_readback.json，当前原生求解器速度设置为合同的0.9倍。FALCON官方0.2m/s属于下肢非零采样命令边界，不能套用手臂。V2历史试验对相对身体X绝对值限速；V3采用一致root_link_state_w，仅在明确行走阶段对额外向前分量应用0.20，允许向后让位。绝对总速0.50及关节、力矩、碰撞、布料、稳定性保护保留；静止探测仍用旧绝对限制。这是版本化的软件仿真验证，不能外推真实机器人安全。',
    '5. **参考速度**：0.05m/s沿同一空间路径名义单程6.61s，长/短帘实际前伸约6.60s，均完整返回。它是已经验证可用的候选，不是尚未测试的0.03/0.08m/s之间的统计最优。当前路径计量中的0.12m姿态权重不是13.88cm原生手部完整半径的保守上界；真实表面运动仍单独检查，不能把参考速度当实际表面速度认证。',
    '6. **长短帘探测**：新版受控长帘9.74/11.63cm、短帘10.03/11.31cm，均通过探测及完整收手门禁。每种本轮只有一个初值复验，不能夸大为所有配置稳定。短帘真实裁短为1.25m，下摆0.77m、顶部2.02m，宽1.2m不变；面密度0.5kg/m²不变，名义总质量1.2→0.75kg，保留材料、附件和碰撞。自主闭环结果另列，受控初始化不冒充自主接近。',
    '7. **直接通过**：新版短/长帘均在27.375s触发相同右手表面保护，没有全身通过。两者相同失败且指端仍未越过帘面，不支持归因为长帘阻力或缠腿。故障时root角速度约[-0.117,1.047,0.645]rad/s；右手相对身体X分量约0.441m/s，绝对手速约0.249m/s。正常步态与当前保护姿态/朝向修正仍有冲突，需要匹配空场与姿态转换验证，不能继续原样刷通行次数。',
    '8. **RGB-D靠右后通行**：已有V25两次短距离右向校正成功并保持原证据。新版V28实际执行8个右向修正命令、视觉误差约2.46cm后停稳，随后进入保护手姿切换；43.72s右踝滚转速度38.54rad/s超过原37rad/s门禁，停止于normal_pass_prepare，尚未向前通过。不是初始化伪装横移，也不是全流程成功。',
    '9. **PPO必要性**：本轮没有训练。探测已有实际成功证据，暂不需要追加基础PPO。通行的姿态/模式转换存在可重复技术限制，先核查正确的保护参考、坐标和测量。既往V1/V3未证明优于原策略，checkpoint192与V2checkpoint28继续隔离，不盲目追加相同训练。',
    '10. **五个视频**：见下方真实文件和证据。07/08优先采用本轮真实RGB-D接近/收回episode，实际深度不达标仍明确显示，若没有完整回位则使用注明CONTROLLED INITIAL STANCE的受控源。09/10/11采用对应最新实际执行episode，失败完整保留，不用其他episode补成成功。源状态/布料为同步10Hz，输出1920×1080/10fps，不插帧；原始本体保留200Hz。',
    '11. **当前队列**：见服务/待执行表。有限批次结束不是研究完成；只读监督不替代真实worker。所有新任务按原账本追加，固定32调用和旧视频8条限制不适用于本轮明确授权。',
    '', '## 视频和可复现证据','']
    index=['# 视频07–11：实际单episode记录',f'更新时间：{now()}','','1920×1080，源10Hz保持10fps；原200Hz遥测另存。无补帧、无跨episode拼接、无新随机布料冒充历史。','']
    for v in videos:
        entry=f'- [{v["filename"]}]({v["path"]}) — `{v["episode"]}`：'
        entry+=f'已验证，{v["evidence"]["frames"]}帧，{v["evidence"]["duration_s"]:.1f}s，黑帧{v["evidence"]["black_frames"]}；停止原因：{v["evidence"].get("technical_stop") or "无技术停止"}'if v['verified']else'尚未生成/验完，不能记为交付。'
        index.append(entry);lines.append(entry)
    (REP/'ORDINARY_VIDEO_INDEX_07_11.md').write_text('\n'.join(index)+'\n')
    lines+=['','V30修订说明：固定原始空间路径及0.05m/s参考，仅改变2cm视觉目标。独立通行使用已有40cm胸前参考并先验空场。保护V3使用一致的root_link_state_w，允许手臂向后柔顺让位；0.20m/s限制额外向前分量，0.50m/s仍限制绝对表面总速，站立原绝对保护和原生关节/力矩/碰撞/稳定性保护继续保留。V28的混合CoM/原点分解仅为旧守门逻辑的近似诊断，不作精确物理贡献认证。','']
    lines+=['V30空场保护姿态在normal_pass_tap、身体前进命令发出前触发表面保护，因此其三个依赖通行任务未启动、不计物理调用。已实现V33：将受控起点离帘面由0.65m改为1.10m，使原地步态转换发生在近场区域外；速度、关节、碰撞和表面保护不变。视频完成后按同一账本追加空场验证，只有空场实际通过才启动长/短帘和靠右通行。未运行任务不算结果，不能假设后台会自动修复未实现代码。','']
    lines+=['',f'当前worker任务：`{cp.get("current_job")}`；已记录当前物理步：{cp.get("native_physics_steps")}。',f'待执行：`{cp.get("remaining_jobs")}`。','', '```json',json.dumps(units,indent=2,ensure_ascii=False),'```','',
    '200Hz同前缀/同参考进度审计：[CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json](CONTROLLED_VS_RGBD_V22_PREFIX_AUDIT.json)。',
    '新运行逐阶段速度、故障样本及源SHA：[ORDINARY_V28_ACTUAL_EVIDENCE.json](ORDINARY_V28_ACTUAL_EVIDENCE.json)。',
    '实际队列续跑：`systemctl --user start sim5090-ordinary-rolling.service`。视频恢复：`systemctl --user start sim5090-ordinary-video-delivery.service`（已校验文件跳过，未验证文件保留，不覆盖）。视频服务在真实物理批次边界串行渲染，结束后登记已实现的V33并恢复物理服务。',
    '', '官方依据：[FALCON命令采样](https://github.com/LeCAR-Lab/FALCON/blob/main/humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py)，[MoveIt时间参数化](https://moveit.picknik.ai/humble/doc/examples/time_parameterization/time_parameterization_tutorial.html)，[Ruckig](https://docs.ruckig.com/)，[Modern Robotics移动操作运动学](https://modernrobotics.northwestern.edu/nu-gm-book-resource/13-5-mobile-manipulation/)。本实现沿现有路径进行平滑时间参数化，没有安装Ruckig或复制其他控制架构。','',
    '原始FALCON ONNX SHA256：`'+checkpoint['onnx_sha256']+'`。未push。']
    (REP/'ORDINARY_EXECUTOR_RESULTS_20261201_ZH.md').write_text('\n'.join(lines)+'\n')
    print('Updated actual delivery:',len(rows),'tasks;',sum(v['verified']for v in videos),'verified videos')

if __name__=='__main__':main()

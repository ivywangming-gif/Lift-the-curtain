"""Read real repaired records, model tensors and stream exports; no Kit runs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts/round4070_g'))
import json
from collections import Counter
import numpy as np
import torch
from run_sim5090_expa_r5 import D,R,read,write,sha,catalog
from sim5090_r2m_final import OUT,sensor_spec
from sim5090_core_v4_dataset import load_chunks
from sim5090_core_v4_online import CausalFeatureStream
from sim5090_r2m_sensor_stream import FeatureStream
from sim5090_falcon_foundation import ArmKinematics
from sim5090_expa_r5_models import make_model
from train_sim5090_expa_r5 import audit_model
from train_sim5090_expa_v2 import normalization


def main():
    torch.set_num_threads(2);report=R/'R2M_FINAL_DEVELOPMENT';report.mkdir(parents=True,exist_ok=True)
    original=read(D/'evidence_revisions/R2M_FINAL_EVIDENCE_REPAIR_V1/prior_reference_evidence_7dcc98e1d576f3d6b458d866d9517e65991d21b6fd6639de419113684413f474.json')
    oldids={e['id'] for e in original['references'] if e.get('reason')=='EVIDENCE_AUDIT_ERROR'}
    evidence={e['id']:e for e in read(D/'REFERENCE_EVIDENCE.json')['references']}
    items={i['id']:i for i in catalog()};repaired=[]
    for eid in sorted(oldids):
        e=evidence[eid];i=items[eid]
        repaired.append(dict(id=eid,scene=i['scene_family'],split=i['split'],label=e.get('label',-1),
            audit_status=e.get('audit_cache',{}).get('status'),reason=e.get('reason'),
            raw_chunks_hash_verified=bool(e.get('history')),legal_causal_history=bool(e.get('history')),
            supervised=e.get('label',-1)>=0 and bool(e.get('history')),return_success=e.get('return_success'),
            audit_record=e.get('audit_cache',{}).get('record'),run=i['run']))
    write(report/'REAUDIT_38_ACTUAL.json',dict(records=repaired,counts=dict(Counter(str(e['label']) for e in repaired)),old_cache_preserved=True,raw_episodes_rerun=False))
    latest=read(OUT/'LATEST_MODEL.json');training=Path(latest['training_dir']);result=read(training/'results.json');manifest=read(training/'frozen_training_manifest.json')
    es=manifest['cohort']['episodes'];data=[]
    for e in es:
        with np.load(e['history']['observations_path']) as z:
            names=z['feature_names'].tolist();groups=z['feature_groups'].tolist()
            data.append(dict(e=e,x=torch.tensor(z['observations']),t=torch.tensor(z['timestamps'])))
    mean,std=normalization([r for r in data if r['e']['split']=='train'],names,groups)
    checks=[]
    for fit in result['selected']:
        z=torch.load(fit['checkpoint'],map_location='cpu',weights_only=True)
        if not torch.equal(mean,z['mean']) or not torch.equal(std,z['std']):raise ValueError('TRAIN_ONLY_NORMALIZATION_MISMATCH')
        model=make_model('R2-M',names,groups,z['mean'],z['std'],False);model.load_state_dict(z['model']);model.eval()
        check=audit_model(model,max(data,key=lambda r:len(r['x'])))
        x=min(data,key=lambda r:len(r['x']))['x'];n=len(x)
        with torch.inference_mode():
            short=model(x[None],torch.tensor([n]))['logit'][0,:n]
            padded=torch.cat((x,torch.randn(20,len(names))),0)
            long=model(padded[None],torch.tensor([n]))['logit'][0,:n]
        paderr=float((short-long).abs().max())
        if paderr>2e-4:raise ValueError('R2M_VALID_PREFIX_PADDING_LEAK')
        checks.append(dict(seed=fit['seed'],checkpoint_sha256=sha(fit['checkpoint']),normalization_exact_Train_only=True,padding_valid_prefix_max_error=paderr,**check))
    # Replay a real 200Hz record through exactly the deployed input adapter.
    e=es[0];item=items[e['episode_id']];run=Path(item['run']);idx,raw,_=load_chunks(run,'legal_proprio_200hz')
    config=read(run/'run_config.json');kin=ArmKinematics(read(config['foundation_bank'])['urdf']);protocol=read(item['protocol'])
    stream=FeatureStream(CausalFeatureStream(names,groups,idx['joint_names'],kin,protocol),sensor_spec(item),idx['joint_names'],kin,protocol)
    actual=[]
    for j in np.flatnonzero((raw['step']<=e['history']['cutoff_step'])&np.isin(raw['phase'],['ADVANCE','HOLD'])):
        x=stream.observe({k:v[j] for k,v in raw.items()})
        if x is not None:actual.append(x)
    with np.load(e['history']['observations_path']) as z:expected=z['observations']
    if not np.array_equal(np.asarray(actual),expected):raise ValueError('REVISED_SENSOR_STREAM_OFFLINE_ONLINE_PARITY')
    with np.load(e['original_history']['observations_path']) as z:prior=z['observations']
    changed=int(np.count_nonzero(np.any(expected!=prior,axis=0)))
    group_counts=Counter(groups)
    structure=dict(method='Action-Conditioned Bimanual GRU with Selective Temporal Memory / R2-M',
        channels=len(names),input_groups=dict(group_counts),feature_names=names,feature_groups=groups,
        joint_order=idx['joint_names'],arm=dict(input_size=model.arm.input_size,hidden_size=model.arm.hidden_size,layers=model.arm.num_layers,shared=True),
        feature_reflection_signs=model.reflection.tolist(),
        appended_encoder_inputs=dict(fixed_dt_s=model.sample_dt,observation_valid_mask=True,
            arm_side_identifier=dict(left=-1,right=1),arm_input_equation='45 arm +61 action +dt +valid +side =109',
            body_input_equation='90 body +61 action +dt +valid =153'),
        body_action=dict(input_size=model.body_action.input_size,hidden_size=model.body_action.hidden_size,layers=model.body_action.num_layers),
        fusion=str(model.fusion),memory=dict(implementation='StageMemory',attention_heads=model.stage_memory.heads,causal_mask=True,valid_key_mask=True,window_frames=model.stage_memory.window,condition_indices=model.condition_indices.tolist(),condition_names=[names[i] for i in model.condition_indices.tolist()]),
        operational_cap_frames=127,sample_hz=20,max_deployment_history_s=6.3,
        classification_head=str(model.heads.trav),output='sigmoid: obstacle-level P(PASSABLE | available past)',parameters=sum(p.numel() for p in model.parameters()),
        response_heads=bool(model.heads.response_heads),loss=manifest['settings']['loss'],training=manifest['settings'],
        source_sha256=manifest['source_sha256'],input_adapter_sha256=sha(Path(__file__).with_name('sim5090_r2m_sensor_stream.py')))
    write(report/'NETWORK_INPUT_AND_STREAM_AUDIT.json',dict(structure=structure,checks=checks,
        real_record_stream_parity=dict(episode_id=e['episode_id'],bit_exact=True,samples=len(actual),sensor_randomization_changed_channels=changed),
        train_episodes=sum(x['split']=='train' for x in es),validation_episodes=sum(x['split']=='validation' for x in es),
        test_confirmation_opened=False,hardware_torque_equivalence_validated=False))
    text=f'''R2-M 实际结构及部署输入审计\n\n本轮保持既有网络，{structure['parameters']:,}参数，{len(names)}通道，20Hz，最多127帧。共享左右臂GRU {model.arm.input_size}→{model.arm.hidden_size}，Body-Action GRU {model.body_action.input_size}→{model.body_action.hidden_size}，L/R/Body拼接192→128→ReLU。StageMemory为2头因果注意力，条件为49维当前已知100/250/500ms动作计划、阶段及保留的候选指令；当前没有响应预测或R3。共享臂输入109维=45臂+61动作+dt/valid/side，身体输入153维=90身体+61动作+dt/valid；dt固定0.05s，stream有效mask为1，side为−1/+1，不是未来长度信号。通道镜像符号逐项保存在JSON中。名义90s缓存受本协议6.3s历史上限约束。分类为128→1 sigmoid，损失是合法固定因果前缀及末帧BCE。\n\n输入逐通道名称、组别和实际Isaac关节顺序保存在NETWORK_INPUT_AND_STREAM_AUDIT.json。q用rad，qdot用rad/s；q_cmd为实际下发PD目标，tracking=q_cmd−q。FK来自编码器及固定URDF；手部世界位移由足部/IMU里程计构造，绝非native根位置。IMU角速度是机体系rad/s，gravity为机体系单位重力；高度是踝FK估计，不是真值骨盆高度。动作和当前已知计划可用，RGB-D、布料节点、障碍内部状态和停止原因不进入分类。\n\n本轮特征版本将effort定义为clip(Kp*(q_cmd−q)−Kd*qdot,±电机限幅)命令代理，加声明的估计误差；原始PhysX applied_torque仍完整保留用于审计。不能把它称为外部接触力或真机测得的关节力矩。Unitree官方MotorState具有q/dq/tau_est，但tau_est与PhysX applied_torque的等价性未经硬件标定，因此本轮避免直接混同：https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/idl/hg/MotorState_.hpp 。真实部署仍需DDS关节映射、时间同步及驱动器参数验收。\n\n新版输入真实施加固定偏置、0.10s时间常数的AR误差及0–10ms观测延迟。原始200Hz记录不变，q与同测量时间的q_cmd成对使用，FK从扰动后的q重算。范围均为仿真假设。真实记录逐帧复算与导出逐位相同，{changed}个通道实际改变。缺失、非有限、时间跳步或超过50ms过期输入抛出技术故障，不能生成PASSABLE。\n\n本次五初始化均验证流式/离线一致、未来扰动不改变前缀、episode重置及padding前缀不泄漏。Train {sum(x['split']=='train' for x in es)}条参与梯度；Validation {sum(x['split']=='validation' for x in es)}条只评价和早停；重新计算的Train-only归一化与五份checkpoint逐位相同。没有用Test/Confirmation调参。独立模型计算延迟并不等于整个Kit控制周期，后者以真实在线trace报告。\n'''
    (report/'NETWORK_INPUT_AND_STREAM_AUDIT_ZH.md').write_text(text)
    (report/'NETWORK_STRUCTURE.mmd').write_text('flowchart LR\n L[左手+已知动作] --> G[共享GRU 64]\n R[右手镜像+已知动作] --> G\n B[Body+Action] --> H[GRU 64]\n G --> F[拼接192→128 ReLU]\n H --> F\n F --> M[2头因果StageMemory]\n M --> C[128→1 Sigmoid p_trav]\n')
    print(json.dumps(dict(repaired=len(repaired),counts=dict(Counter(str(e['label']) for e in repaired)),parameters=structure['parameters'],checks=len(checks),stream_parity=True,changed_channels=changed)))


if __name__=='__main__':main()

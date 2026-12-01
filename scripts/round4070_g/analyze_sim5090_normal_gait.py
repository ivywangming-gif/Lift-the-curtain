"""Read-only physical outcomes of targeted gait training, including failures."""
import json
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def main():
    paths=list(OUT.glob('normal_gait_adaptation_v*.json'))
    manifest=read(max(paths,key=lambda p:int(p.stem.rsplit('v',1)[1])));results=[]
    for job in manifest['jobs']:
        run=OUT/'normal_gait_queue'/job['id'];summary=run/'summary.json'
        if not summary.exists():
            if (run/'training_updates.json').exists():
                updates=read(run/'training_updates.json')
                intervention=read(run/'safety_intervention.json') if (run/'safety_intervention.json').exists() else None
                state=read(run/'state.json') if (run/'state.json').exists() else {}
                results.append(dict(id=job['id'],mode='train',actual_updates=len(updates),
                    transitions=updates[-1]['transitions'] if updates else 0,
                    native_steps=state.get('native_physics_steps'),failures=state.get('failures'),
                    status='INTERRUPTED_SAFETY_REPAIR' if intervention else 'RUNNING_NO_FINAL_SUMMARY',
                    training_updates_sha256=sha(run/'training_updates.json'),
                    safety_intervention=intervention,capability_accepted=False))
            continue
        s=read(summary);row=dict(id=job['id'],mode=s['mode'],actual_updates=s.get('actual_updates',0),
            transitions=s.get('transitions'),native_steps=s.get('native_physics_steps'),
            status=s['status'],failures=s.get('failures'),summary_sha256=sha(summary),
            capability_accepted=False)
        if s['mode']=='train':
            updates=read(run/'training_updates.json')
            row['accepted_actor_cycles']=sum(not u.get('actor_step_rejected',False) for u in updates)
            contract=read(run/'normal_gait_contract.json')
            row['extra_virtual_surface_guard_applied_in_training']=contract.get('strict_surface_guard_in_training',False)
        if s['mode']=='eval' and (run/'proprio_200hz/index.json').exists():
            data={k:[] for k in ('time','root','base_command','palm_velocity','qdot')}
            for ch in read(run/'proprio_200hz/index.json')['chunks']:
                assert sha(ch['path'])==ch['sha256']
                with np.load(ch['path']) as z:
                    for k in data:data[k].append(z[k])
            a={k:np.concatenate(v) for k,v in data.items()};t=a['time'];r=a['root'][:,0]
            reference=(t>=9)&(t<10)
            if reference.any():row['actual_forward_displacement_m']=float(r[-1,0]-r[reference,0].mean())
            for lo,hi,key in [(11,16,'free'),(21,26,'near'),(28,31,'stopped')]:
                use=(t>=lo)&(t<hi)
                if not use.any():continue
                row[key+'_observed_samples']=int(use.sum())
                row[key+'_native_root_speed_rms_mps']=float(np.sqrt(np.mean(np.sum(r[use,7:9]**2,axis=-1))))
                row[key+'_actual_displacement_xy_m']=(r[use][-1,:2]-r[use][0,:2]).tolist()
                row[key+'_palm_speed_peak_mps']=float(np.linalg.norm(a['palm_velocity'][use],axis=-1).max())
            row['capability_accepted']=bool(s['status']=='COMPLETED' and not s.get('failures')
                and row.get('actual_forward_displacement_m',0)>.9
                and row.get('stopped_native_root_speed_rms_mps',99)<.05
                and np.linalg.norm(row.get('stopped_actual_displacement_xy_m',[99,99]))<.12)
            row['capability_scope']='Empty forward normal/near gait and settled-stop screen only; not target-position, cloth interaction, return-probe or full-body passage certification'
        results.append(row)
    cp=read(OUT/'NORMAL_GAIT_TRAINING_CHECKPOINT.json')
    report=dict(schema='NORMAL_GAIT_ACTUAL_RESULTS_V1',checkpoint_status=cp.get('status'),
        current_job=cp.get('current_job'),results=results,research_complete=False,
        policy_selection='Original frozen FALCON remains primary until independent task evidence demonstrates improvement',
        training_guard_limitation='V1 pilot and interrupted V2 used original motor/ground/contact/stability guards but not the extra virtual-plane hand surface guard. V3 repairs this; earlier training is not a fully guarded capability result.',
        checkpoint192='Quarantined, never loaded by this curriculum')
    write(REPORT/'NORMAL_GAIT_ACTUAL_RESULTS.json',report)
    lines=['# 专项步态真实结果','',f'后台状态：{cp.get("status")}；当前任务：{cp.get("current_job")}。',
        '训练reward/checkpoint不等于能力。原FALCON仍为首选，微调方案只作独立评价。','',
        '|实际任务|状态|更新|transitions|物理步|保护次数|空场能力筛查|','|---|---|---:|---:|---:|---:|---|']
    for r in results:lines.append(f'|{r["id"]}|{r["status"]}|{r["actual_updates"]}|{r.get("transitions")}|{r.get("native_steps")}|{r.get("failures")}|{r["capability_accepted"]}|')
    lines+=['','空场筛查不能认证帘幕通行。不同质量/惯量初值为独立物理评价；未运行不补造。详细位移、停止及原始结果SHA见JSON。',
        'V1短训练及V2中断续训没有启用附加虚拟近场手部表面门禁；电机/碰撞/稳定保护仍在。V3已将同一门禁纳入训练，旧数据保留且不作能力通过证据。',
        '暂未证明微调全面优于原FALCON，不恢复正式通行性监督采集。']
    (REPORT/'NORMAL_GAIT_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()

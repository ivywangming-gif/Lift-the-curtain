"""Read-only physical outcomes of targeted gait training, including failures."""
import json
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,write,sha

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'


def main():
    manifest=read(OUT/'normal_gait_adaptation_v1.json');results=[]
    for job in manifest['jobs']:
        run=OUT/'normal_gait_queue'/job['id'];summary=run/'summary.json'
        if not summary.exists():continue
        s=read(summary);row=dict(id=job['id'],mode=s['mode'],actual_updates=s.get('actual_updates',0),
            transitions=s.get('transitions'),native_steps=s.get('native_physics_steps'),
            status=s['status'],failures=s.get('failures'),summary_sha256=sha(summary),
            capability_accepted=False)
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
        checkpoint192='Quarantined, never loaded by this curriculum')
    write(REPORT/'NORMAL_GAIT_ACTUAL_RESULTS.json',report)
    lines=['# 专项步态真实结果','',f'后台状态：{cp.get("status")}；当前任务：{cp.get("current_job")}。',
        '训练reward/checkpoint不等于能力。原FALCON仍为首选，微调方案只作独立评价。','',
        '|实际任务|状态|更新|transitions|物理步|保护次数|空场能力筛查|','|---|---|---:|---:|---:|---:|---|']
    for r in results:lines.append(f'|{r["id"]}|{r["status"]}|{r["actual_updates"]}|{r.get("transitions")}|{r.get("native_steps")}|{r.get("failures")}|{r["capability_accepted"]}|')
    lines+=['','空场筛查不能认证帘幕通行。不同质量/惯量初值为独立物理评价；未运行不补造。详细位移、停止及原始结果SHA见JSON。',
        '暂未证明微调全面优于原FALCON，不恢复正式通行性监督采集。']
    (REPORT/'NORMAL_GAIT_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()

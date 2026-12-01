"""CPU-only audit of the final empty/cloth initial-condition counterpart.

The two source snapshots differ; matched protocol/initial-state bytes and a
single pair support diagnosis, not deterministic causal proof or new labels.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT

OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(name):
    p=OUT/'ordinary_skills_queue'/name
    result=json.loads((p/'ordinary_skill_result.json').read_text())
    config=json.loads((p/'run_config.json').read_text())
    ledger=json.loads((OUT/'ORDINARY_SKILLS_CHECKPOINT.json').read_text())
    attempt=next(row for row in ledger['attempts'] if row['id']==name)
    assert sha(attempt['manifest'])==attempt['manifest_sha256']
    manifest=json.loads(Path(attempt['manifest']).read_text())
    assert result['native_steps']==attempt['native_physics_steps']
    assert sha(manifest['frozen_onnx']['path'])==manifest['frozen_onnx']['sha256']
    keys=('step','time','q','q_cmd','effort','action','root','upper_ref')
    rows={k:[] for k in keys};index=json.loads((p/'proprio_200hz/index.json').read_text())
    for ch in index['chunks']:
        assert sha(ch['path'])==ch['sha256']
        with np.load(ch['path']) as z:
            assert len(z['step'])==ch['samples']
            for k in keys:rows[k].append(z[k])
    data={k:np.concatenate(v) for k,v in rows.items()}
    assert len(data['step'])==len(np.unique(data['step']))
    assert np.all(np.diff(data['step'])==1)
    assert np.allclose(np.diff(data['time']),.005,atol=1e-8)
    assert len(data['step'])==result['native_steps']
    trace=np.load(p/'standing_trace.npz')
    assert np.array_equal(trace['step'],data['step'])
    assert np.allclose(trace['time_s'],data['time'],atol=1e-8)
    return dict(path=str(p),config=config,result=result,raw=data,trace=trace,names=json.loads((p/'native_contract.json').read_text())['joint_names'],manifest=manifest,attempt=attempt)

def main():
    cloth=load('ordinary_v10_surface_probe_s7341');empty=load('ordinary_v13_empty_contact_pair_s7341')
    assert cloth['names']==empty['names']
    checks={}
    for field in ('standing_protocol','initial_pose','foundation_bank','foundation_criteria'):
        captured={label:v['manifest']['inputs'][v['config'][field]] for label,v in (('cloth',cloth),('empty',empty))}
        assert all(sha(v['config'][field])==captured[label] for label,v in (('cloth',cloth),('empty',empty)))
        checks[field]=dict(cloth=cloth['config'][field],empty=empty['config'][field],captured_sha256=captured,same_bytes=captured['cloth']==captured['empty'])
    for field in ('seed','cloth_stand_off_m','height','physics_dt','solver_position_iterations','solver_velocity_iterations','upper_target_rate','upper_residual_bound','official_upper_residual'):
        checks[field]=dict(cloth=cloth['config'][field],empty=empty['config'][field],equal=cloth['config'][field]==empty['config'][field])
    assert all(v.get('same_bytes',v.get('equal')) for v in checks.values()),checks
    assert cloth['manifest']['frozen_onnx']==empty['manifest']['frozen_onnx']
    cr,er=cloth['raw'],empty['raw'];ct,et=cloth['trace'],empty['trace']
    n=min(len(cr['time']),len(er['time']));assert np.allclose(cr['time'][:n],er['time'][:n],atol=1e-8)
    summary=[]
    for lo,hi in ((10.,14.),(14.,18.),(18.,21.),(21.,22.)):
        mask=(cr['time'][:n]>=lo)&(cr['time'][:n]<hi)
        if not mask.any():continue
        metrics={}
        for key in ('q','q_cmd','effort','action','upper_ref'):
            delta=cr[key][:n][mask]-er[key][:n][mask];metrics[key+'_rms_delta']=float(np.sqrt(np.mean(delta**2)))
        summary.append(dict(window_s=[lo,hi],matched_samples=int(mask.sum()),**metrics))
    outcome=[]
    for name,v in (('cloth',cloth),('empty',empty)):
        r=v['result'];z=v['trace'];t=z['time_s'];mask=(t>=10)&(t<=min(ct['time_s'][-1],et['time_s'][-1]))
        outcome.append(dict(condition=name,id=Path(v['path']).name,steps=r['native_steps'],phase=r['phase'],physical_error=r.get('physical_error'),technical_error=r.get('technical_error'),worker_acceptance=r['acceptance'],depth=r.get('peak_depth_behind_initial_plane_m'),common_window_tip_x_range_m=np.ptp(z['tip'][mask,:,0],axis=0).tolist(),native_steps_with_hash_verified=len(v['raw']['step'])))
    groups={side:[i for i,name in enumerate(cloth['names']) if name.startswith(side+'_') and any(part in name for part in ('shoulder','elbow','wrist'))] for side in ('left','right')}
    group_rows=[]
    for lo,hi in ((14.,18.),(18.,21.),(21.,22.)):
        mask=(cr['time'][:n]>=lo)&(cr['time'][:n]<hi)
        for side,indices in groups.items():
            row=dict(window_s=[lo,hi],side=side,joint_names=[cloth['names'][i] for i in indices])
            for label,raw in (('cloth',cr),('empty',er)):
                q=raw['q'][:n].reshape(n,-1)[mask][:,indices]
                target=raw['q_cmd'][:n].reshape(n,-1)[mask][:,indices]
                effort=raw['effort'][:n].reshape(n,-1)[mask][:,indices]
                row[label+'_tracking_rmse_rad']=float(np.sqrt(np.mean((q-target)**2)))
                row[label+'_applied_torque_rms_Nm']=float(np.sqrt(np.mean(effort**2)))
            group_rows.append(row)
    figure=make_figure(cloth,empty,groups)
    sources=[v['manifest']['sources'] for v in (cloth,empty)]
    source_hash_differences={k:dict(cloth=sources[0].get(k),empty=sources[1].get(k)) for k in sources[0].keys()|sources[1].keys() if sources[0].get(k)!=sources[1].get(k)}
    result=dict(scope='Single initial-condition counterpart, not independent-configuration confirmation or scientific label collection',checks=checks,source_difference='V10 cloth vs V13/V12 empty execution snapshot; walk helper change is inactive under zero blend, but native nondeterminism and differing snapshot remain limitations.',source_hash_differences=source_hash_differences,captured_attempt_manifests=[dict(path=v['attempt']['manifest'],sha256=v['attempt']['manifest_sha256']) for v in (cloth,empty)],common_time_end_s=float(cr['time'][n-1]),raw_first_sample_q_max_abs_delta_rad=float(np.max(abs(cr['q'][0]-er['q'][0]))),raw_first_sample_root_max_abs_delta=float(np.max(abs(cr['root'][0]-er['root'][0]))),windows=summary,arm_feedback=group_rows,outcome=outcome,figure=dict(path=str(figure),sha256=sha(figure)),interpretation='Similar pre-extension state and same intended references, then diverging feedback during cloth interaction. One empty completion does not prove contact is the unique cause, nor demonstrate a robust contact controller. Torque is applied-motor feedback, not a measured external contact force.')
    (REPORT/'ORDINARY_FINAL_CONTACT_PAIR_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(checks=checks,windows=summary,outcome=outcome),ensure_ascii=False))

def make_figure(cloth,empty,groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for label,v,style in (('Cloth',cloth,'-'),('Empty',empty,'--')):
        z,raw=v['trace'],v['raw'];t=z['time_s'];rt=raw['time']
        base=np.mean(z['tip'][(t>=13)&(t<14)],axis=0)
        for h,side,color in ((0,'left','tab:blue'),(1,'right','tab:orange')):
            axes[0,0].plot(t,100*(z['tip'][:,h,0]-base[h,0]),style,color=color,label=f'{label} {side}')
        indices=groups['right'];q=raw['q'].reshape(len(rt),-1)[:,indices]
        target=raw['q_cmd'].reshape(len(rt),-1)[:,indices]
        torque=raw['effort'].reshape(len(rt),-1)[:,indices]
        axes[0,1].plot(rt,np.sqrt(np.mean((q-target)**2,axis=-1)),style,label=label)
        axes[1,0].plot(rt,np.sqrt(np.mean(torque**2,axis=-1)),style,label=label)
        axes[1,1].plot(t,np.linalg.norm(z['hand_link_angular_velocity'][:,1],axis=-1),style,label=label)
    titles=('Actual fixed hand-tip forward travel from 13-14 s baseline',
            'Right-arm PD target tracking error (7 native-order joints)',
            'Right-arm applied motor torque (not external contact force)',
            'Right-hand native link angular speed')
    for ax,title,ylabel in zip(axes.flat,titles,('Travel (cm)','RMSE (rad)','RMS (N m)','Angular speed (rad/s)')):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Actual physics time (s)');ax.set_ylabel(ylabel)
        ax.set_xlim(12,24);ax.axvline(14,color='gray',ls=':',label='Extend start')
        ax.axvline(21.97,color='red',ls=':',label='Cloth protection stop');ax.grid(alpha=.2)
        ax.legend(fontsize=7,loc='upper left')
    fig.suptitle('Seed 7341: empty/ordinary-cloth counterpart, 200 Hz actual data\nCloth ends at 21.97 s; no filled continuation. One pair, different source snapshots.',fontsize=11)
    path=REPORT/'ORDINARY_SKILL_FIGURES/FINAL_EMPTY_CLOTH_PAIR.png'
    fig.savefig(path,dpi=150);plt.close(fig)
    return path

if __name__=='__main__':main()

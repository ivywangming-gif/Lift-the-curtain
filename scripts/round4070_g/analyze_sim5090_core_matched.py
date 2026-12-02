"""Descriptive matched physical histories; no label fitting or onset claims.

Only the common actually observed time interval is compared. Technical tails
remain truncated. A single matched draw cannot establish statistical separation.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_v1 import ROOT,read,write,sha
from sim5090_core_dataset import OUT,REP


def analyze(ids=None,prefix='MATCHED_WALL',mass_g_m2=250,seed=7362):
    recovery=ids is not None
    ids=ids or {
        'No wall':'ordinary_core_v1r2_pilot250_BI_B_WALL_NOWALL_probe',
        '2 cm':'ordinary_core_v1r2_pilot250_BI_B_WALL_02CM_probe',
        '4 cm':'ordinary_core_v1r3_pilot250_BI_B_WALL_04CM_probe',
        '6 cm':'ordinary_core_v1r2_pilot250_BI_B_WALL_06CM_probe'}
    audit={r['id']:r for r in read(OUT/'run_audit_v1.json')['jobs']};data={};stats=[]
    for label,run in ids.items():
        row=audit[run];meta=row.get('history')
        if not meta:continue
        path=ROOT/meta['observations_path']
        if sha(path)!=meta['observations_sha256']:raise ValueError('Matched physical source changed')
        with np.load(path,allow_pickle=False)as d:x=d['observations'];names=d['feature_names'].tolist();t=d['timestamps']-d['timestamps'][0];phase=d['phase']
        lookup={n:i for i,n in enumerate(names)}
        track=[];load=[]
        for side in ('left','right'):
            arm=[i for i,n in enumerate(names)if n.startswith('tracking_error/'+side+'_')and any(k in n for k in('shoulder','elbow','wrist'))]
            effort=[i for i,n in enumerate(names)if n.startswith('effort/'+side+'_')and any(k in n for k in('shoulder','elbow','wrist'))]
            track.append(np.sqrt((x[:,arm]**2).mean(1)));load.append(np.linalg.norm(x[:,effort],axis=1))
        run_result=read(ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ordinary_skills_queue'/run/'ordinary_skill_result.json')
        data[label]=dict(t=t,phase=phase,upper_reference=x[:,[i for i,n in enumerate(names)if n.startswith('action/upper_reference_')]],progress=x[:,[lookup[s+'/delta/x']for s in('left','right')]],reference=x[:,[lookup[s+'/reference_progress/x']for s in('left','right')]],tracking=np.stack(track,1),effort=np.stack(load,1))
        stats.append(dict(condition=label,run_id=run,physics_status=row['status'],physics_steps=run_result['native_steps'],actual_history_s=float(t[-1]),physical_error=run_result.get('physical_error'),peak_depth_m=run_result['peak_depth_behind_initial_plane_m'],full_return=run_result['acceptance']['full_return'],observations_sha256=sha(path)))
    if len(data)<2:return
    common=min(v['t'][-1]for v in data.values());fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True)
    for col,side in enumerate(('Left','Right')):
        for r,(key,unit)in enumerate((('reference','Reference progress (m)'),('progress','Actual progress (m)'),('tracking','Tracking RMS (rad)'),('effort','Effort proxy norm (Nm)'))):
            ax=axes[r,col]
            for label,d in data.items():
                keep=d['t']<=common;ax.plot(d['t'][keep],d[key][keep,col],label=label)
            ax.set_ylabel(unit);ax.grid(alpha=.25)
            if r==0:ax.set_title(side+' — common observed interval')
        axes[-1,col].set_xlabel('Time since actual ADVANCE began (s)')
    axes[0,0].legend(ncol=2);fig.suptitle(f'Core V1 matched {mass_g_m2} g/m² histories — one physical draw; no inferred future samples')
    fig.tight_layout();path=REP/(prefix+'_COMMON_TIME.png');fig.savefig(path,dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,8),sharex=True)
    for col,side in enumerate(('Left','Right')):
        for rr,(key,unit)in enumerate((('progress','Actual progress (m)'),('tracking','Tracking RMS (rad)'),('effort','Effort proxy norm (Nm)'))):
            ax=axes[rr,col]
            for label,d in data.items():ax.plot(d['t'],d[key][:,col],label=label)
            ax.axvspan(0,common,color='gray',alpha=.12);ax.set_ylabel(unit);ax.grid(alpha=.25)
            if rr==0:ax.set_title(side+' — each recorded history ends at its actual cutoff')
        axes[-1,col].set_xlabel('Time since ADVANCE began (s)')
    axes[0,0].legend(ncol=2);fig.suptitle('Available measured histories; technical stops have no fabricated tail')
    fig.tight_layout();fig.savefig(REP/(prefix+'_AVAILABLE_HISTORY.png'),dpi=160);plt.close(fig)
    differences=[];base=data['No wall']
    for label,d in data.items():
        if label=='No wall':continue
        until=min(base['t'][-1],d['t'][-1]);keep=base['t']<=until;t=base['t'][keep];j=np.searchsorted(d['t'],t+1e-8,side='right')-1;j=np.maximum(j,0)
        command_diff=np.max(abs(base['upper_reference'][keep]-d['upper_reference'][j]),axis=1);changed=np.flatnonzero(command_diff>1e-4)
        equivalent=np.arange(len(t))<(int(changed[0])if len(changed)else len(t))
        differences.append(dict(condition=label,shared_time_s=float(until),
            first_executed_reference_divergence_s=float(t[changed[0]])if len(changed)else None,
            pre_reference_divergence_progress_difference_m=np.max(abs(base['progress'][keep][equivalent]-d['progress'][j][equivalent]),0).tolist()if equivalent.any()else None,
            pre_reference_divergence_tracking_difference_rad=np.max(abs(base['tracking'][keep][equivalent]-d['tracking'][j][equivalent]),0).tolist()if equivalent.any()else None,
            max_abs_progress_difference_m=np.max(np.abs(base['progress'][keep]-d['progress'][j]),0).tolist(),
            max_abs_tracking_difference_rad=np.max(np.abs(base['tracking'][keep]-d['tracking'][j]),0).tolist(),
            max_abs_effort_difference_nm=np.max(np.abs(base['effort'][keep]-d['effort'][j]),0).tolist()))
    # Command-progress comparisons use the first observed frame at each level;
    # stopping or freezing can make higher levels genuinely unavailable.
    levels=[.01,.03,.05,.08,.10];progress_rows=[]
    for label,d in data.items():
        for level in levels:
            reached=np.flatnonzero(d['reference'].mean(1)>=level)
            if not len(reached):progress_rows.append(dict(condition=label,reference_m=level,status='NOT_OBSERVED'));continue
            i=int(reached[0]);progress_rows.append(dict(condition=label,reference_m=level,status='ACTUALLY_OBSERVED',time_since_advance_s=float(d['t'][i]),left_actual_m=float(d['progress'][i,0]),right_actual_m=float(d['progress'][i,1]),left_tracking_rad=float(d['tracking'][i,0]),right_tracking_rad=float(d['tracking'][i,1])))
    result=dict(status='COMPLETED_DESCRIPTIVE_ONLY',matched_material_g_m2=mass_g_m2,controlled_stand_off_m=.425,seed=seed,common_time_s=float(common),runs=stats,by_actual_reference_progress=progress_rows,pairwise_measured_differences=differences,
        first_divergence_statistically_established=False,independent_draws=1,early_stop_valid_labels=False,technical_failures_not_blocked=True,
        limitation='Only actually recorded common intervals and command progress are compared. RGBD docking has real initial-state variation. Do not fill missing future or claim statistically established onset from one family.'if recovery else'2cm protection ends the common all-four interval. Later 4/6cm signals remain available individually; do not fill the missing 2cm future or infer time normalization from future run duration.')
    write(REP/(prefix+'_RESPONSE_ANALYSIS.json'),result);print(json.dumps(dict(common_time_s=common,runs=len(data),figure=str(path))))

def recovery_analysis():
    audit=read(OUT/'run_audit_v1.json')['jobs']
    candidates={r['scene_id']:r for r in audit if r.get('matched_family')=='recovery_matched_train_001'and r['role']=='probe'and r.get('history')}
    cases=[('RECOVERY_MATCHED_WALL',{'BI_B_WALL_NOWALL':'No wall','BI_B_WALL_02CM':'2 cm','BI_B_WALL_04CM':'4 cm','BI_B_WALL_06CM':'6 cm'}),('RECOVERY_MATCHED_TOPOLOGY',{'BI_B_WALL_NOWALL':'No wall','BI_C_LEFT_BOTTOM_CORNER':'Left fixed','BI_C_RIGHT_BOTTOM_CORNER':'Right fixed','BI_C_THREE_MISSING_BOTTOM_LEFT':'Triangle L','BI_C_THREE_MISSING_BOTTOM_RIGHT':'Triangle R','BI_C_FOUR_CORNERS':'Four corners','BI_F_TOP_RAIL':'Top rail'})]
    for prefix,scenes in cases:
        ids={name:candidates[sid]['id']for sid,name in scenes.items()if sid in candidates}
        if 'No wall'in ids and len(ids)>=2:
            signature={sid:candidates[sid]['history']['observations_sha256']for sid in scenes if sid in candidates}
            marker=REP/(prefix+'_SOURCE_SIGNATURE.json')
            if not marker.exists()or read(marker)!=signature:
                analyze(ids,prefix,252,7364);write(marker,signature)


if __name__=='__main__':analyze()

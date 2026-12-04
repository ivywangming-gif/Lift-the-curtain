"""Read-only physical costs and denominator-aware Experiment A metrics."""
from collections import Counter
from pathlib import Path
import numpy as np
from sim5090_core_v4_dataset import load_chunks, read, sha


def physical_cost(item, trace):
    run=Path(item['run'])
    _, raw, sources=load_chunks(run,'legal_proprio_200hz')
    mask=np.isin(raw['phase'],['ADVANCE','HOLD'])
    if not mask.any():return dict(cost_status='NO_PROBE_SAMPLES')
    start=float(raw['time'][mask][0]); end=float(raw['time'][mask][-1])
    dec=trace.get('committed_decision')or{}
    committed=dec.get('simulation_time_s')
    at=int(np.searchsorted(raw['time'],committed if committed is not None else end,side='right')-1)
    at=max(0,min(at,len(raw['time'])-1))
    effort=np.abs(raw['effort'][mask]); tracking=np.abs(raw['q_cmd'][mask]-raw['q'][mask])
    g=raw['gravity'][mask]
    out=dict(cost_status='RAW_200HZ',cost_window_start_s=start,cost_window_end_s=end,
             probe_samples_200hz=int(mask.sum()),peak_abs_joint_tracking_error_rad=float(tracking.max()),
             peak_abs_effort_proxy=float(effort.max()),
             summed_abs_effort_proxy_integral=float(effort.sum()*.005),
             effort_integral_duration_s=float(mask.sum()*.005),
             max_abs_pitch_rad=float(np.abs(np.arcsin(np.clip(g[:,0],-1,1))).max()),
             max_abs_roll_rad=float(np.abs(np.arctan2(-g[:,1],-g[:,2])).max()),
             torque_proxy_is_not_endpoint_force=True,raw_index_sha256=sha(run/'legal_proprio_200hz/index.json'))
    # Native states are independent evaluation only, never model features.
    with np.load(run/'standing_trace.npz',allow_pickle=False)as z:
        t=z['time_s'];use=(t>=start)&(t<=end)
        plane=float(read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m'])
        depth=z['tip'][:,:,0]-plane
        d_at=max(0,min(len(t)-1,int(np.searchsorted(t,committed if committed is not None else end,side='right')-1)))
        roots=z['root'][use,:3]
        for h,side in enumerate(('left','right')):
            out[side+'_depth_at_decision_m']=float(depth[d_at,h])
            out[side+'_max_probe_depth_m']=float(depth[use,h].max())
        out['pelvis_fore_aft_range_m']=float(np.ptp(roots[:,0]))
        out['initial_tip_depth_difference_m']=float(depth[np.flatnonzero(use)[0],0]-depth[np.flatnonzero(use)[0],1])
    timing=dec.get('control_timing',{})
    out['max_forward_travel_after_stop_command_m']=timing.get('max_forward_travel_after_stop_command_m')
    for key,stamp in [('reaction_s','t_actual_advance_stopped'),('retract_after_decision_s','t_retract_complete')]:
        out[key]=(float(timing[stamp])-committed)if committed is not None and timing.get(stamp)is not None else None
    return out


def rate(n,d):return n/d if d else None


def metrics(rows):
    valid=[r for r in rows if r['label']in('P','B')]
    decided=[r for r in valid if r.get('decision')in('PASSABLE','BLOCKED')]
    conf=Counter(('TP'if r['decision']=='PASSABLE'else'FN')if r['label']=='P'else('FP'if r['decision']=='PASSABLE'else'TN')for r in decided)
    tp,tn,fp,fn=[conf[k]for k in('TP','TN','FP','FN')]
    nP=sum(r['label']=='P'for r in valid);nB=sum(r['label']=='B'for r in valid)
    early=lambda r:bool(r.get('correct')and(str(r.get('decision_source','')).startswith('EARLY_EVIDENCE_')or r.get('decision_source')=='EARLY_CALIBRATED_PASSABLE'))
    tP=rate(sum(early(r)and r['label']=='P'for r in valid),nP);tB=rate(sum(early(r)and r['label']=='B'for r in valid),nB)
    out=dict(actual_runs=len(rows),valid_reference=len(valid),P=nP,B=nB,U=len(rows)-len(valid),
             independent_configurations=len({r['physical_config_id']for r in valid}),
             independent_families=len({r.get('analysis_outer_family',r['physical_family'])for r in valid}),
             **{k:conf[k]for k in('TP','TN','FP','FN')},
             completed_accuracy=rate(tp+tn,len(decided)),all_reference_correct_decision_rate=rate(tp+tn,len(valid)),
             balanced_accuracy=(tp/nP+tn/nB)/2 if nP and nB else None,
             precision=rate(tp,tp+fp),recall=rate(tp,nP),F1=rate(2*tp,2*tp+fp+fn),
             false_pass=rate(fp,nB),false_reject=rate(fn,nP),TCDR_P=tP,TCDR_B=tB,
             Balanced_TCDR=(tP+tB)/2 if tP is not None and tB is not None else None,
             budget_fallback_rate=rate(sum(r.get('decision_source')=='BUDGET_FALLBACK_BLOCKED'for r in valid),len(valid)),
             safety_override_rate=rate(sum(r.get('decision_source')=='SAFETY_OVERRIDE'for r in valid),len(valid)),
             no_decision_rate=rate(len(valid)-len(decided),len(valid)),reference_coverage=rate(len(valid),len(rows)),
             execution_success_rate=rate(sum(r['execution_success']for r in valid),len(valid)),
             ci95=None,ci_status='INSUFFICIENT_INDEPENDENT_FAMILIES_FOR_FORMAL_COMPARISON',
             scope='A1_DEVELOPMENT_ONLINE_UNCALIBRATED')
    subsets={'all_decisions':decided,'correct_decisions':[r for r in decided if r.get('correct')],
             'P':[r for r in decided if r['label']=='P'],'B':[r for r in decided if r['label']=='B']}
    for group,rr in subsets.items():
        t=[r['decision_time_s']for r in rr if r.get('decision_time_s')is not None]
        for name,fnc in [('mean',np.mean),('median',np.median),('p90',lambda x:np.percentile(x,90)),('p95',lambda x:np.percentile(x,95))]:
            out[group+'_'+name+'_s']=float(fnc(t))if t else None
    out['error_episode_ids']=';'.join(r['id']for r in valid if not r.get('correct'))
    return out


def deadlines(rows):
    valid=[r for r in rows if r['label']in('P','B')];out=[]
    for t in np.arange(.5,36,.5):
        for evidence_only in (False,True):
            rates=[];row=dict(deadline_s=float(t),evidence_only=evidence_only,valid_reference=len(valid))
            for label in ('P','B'):
                rr=[r for r in valid if r['label']==label]
                good=sum(bool(r.get('correct')and r.get('decision_time_s')is not None and r['decision_time_s']<=t and
                              (not evidence_only or r.get('decision_source')in('EARLY_EVIDENCE_PASSABLE','EARLY_CALIBRATED_PASSABLE','EARLY_EVIDENCE_BLOCKED','FULL_BUDGET_EVIDENCE_PASSABLE','FULL_BUDGET_EVIDENCE_BLOCKED')))for r in rr)
                row[label]=rate(good,len(rr));rates.append(row[label])
            row['balanced']=sum(rates)/2 if all(x is not None for x in rates)else None
            out.append(row)
    return out

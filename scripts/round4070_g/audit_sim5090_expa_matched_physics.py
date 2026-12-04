"""Paired 200 Hz observed response differences, not a causal wall certificate."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from run_sim5090_core_v4_experiment_a import A,ROOT,read,write,sha


def raw(item):
    p=Path(item['run'])/'legal_proprio_200hz/index.json'
    if not p.exists():return None
    index=read(p);parts=defaultdict(list)
    for c in index['chunks']:
        cp=Path(c['path'])
        if sha(cp)!=c['sha256']:raise ValueError('RAW_CHUNK_CHANGED')
        with np.load(cp,allow_pickle=False)as z:
            keep=np.isin(z['phase'],['ADVANCE','HOLD'])&z['valid'].astype(bool)
            for key in('time','phase','q','q_cmd','effort','fk','own_height','upper_ref'):
                parts[key].append(z[key][keep].copy())
    r={k:np.concatenate(v)for k,v in parts.items()}
    if not len(r['time']):return None
    r['time']=r['time']-r['time'][0]
    names=index['joint_names']
    r['tracking']=np.stack([np.sqrt(np.mean((r['q_cmd'][:,[i for i,n in enumerate(names)if n.startswith(side)and any(k in n for k in('shoulder','elbow','wrist'))]]-
        r['q'][:,[i for i,n in enumerate(names)if n.startswith(side)and any(k in n for k in('shoulder','elbow','wrist'))]])**2,axis=1))for side in('left','right')],axis=1)
    r['load']=np.stack([np.mean(np.abs(r['effort'][:,[i for i,n in enumerate(names)if n.startswith(side)and any(k in n for k in('shoulder','elbow','wrist'))]]),axis=1)for side in('left','right')],axis=1)
    r['fk_progress']=r['fk'][:,:,0]-r['fk'][0,:,0]
    return r


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=A/'continuation_r4/matched_physics';out.mkdir(exist_ok=True)
    cat=read(A/'CATALOG.json')['jobs'];refs=[i for i in cat if i['role']=='reference'and i['split']in('train','validation')and
        i.get('recovery_capture_policy')=='EXPA_RECOVERY_STATIONARY_FULL_REFERENCE_V3'and i['scene_family']in('S1','S2','S4','S5','S6')]
    grouped=defaultdict(dict)
    for i in refs:grouped[(i['physical_family'],i['seed'])][i['scene_family']]=i
    pairs=[];cache={}
    for key,scenes in grouped.items():
        free=scenes.get('S1')or scenes.get('S2')
        if free is None:continue
        for family in('S4','S5','S6'):
            wall=scenes.get(family)
            if wall is None:continue
            for item in(free,wall):
                if item['id']not in cache:cache[item['id']]=raw(item)
            a,b=cache[free['id']],cache[wall['id']]
            if a is None or b is None:continue
            duration=min(a['time'][-1],b['time'][-1]);grid=np.arange(0,duration+.00001,.005)
            def values(r,k):
                x=r[k].reshape(len(r['time']),-1)
                return np.stack([np.interp(grid,r['time'],x[:,j])for j in range(x.shape[1])],axis=-1)
            track=values(b,'tracking')-values(a,'tracking');load=values(b,'load')-values(a,'load');fk=values(b,'fk_progress')-values(a,'fk_progress')
            commands=values(b,'upper_ref')-values(a,'upper_ref')
            cmd_signal=np.max(np.abs(commands),axis=1)>=.005
            cmd_streak=np.flatnonzero(np.convolve(cmd_signal.astype(int),np.ones(20,dtype=int),'valid')>=20)if len(grid)>=20 else []
            baseline=grid<=.25
            # Prespecified descriptive departure: >=2cm FK OR0.03rad RMS
            # OR1Nm average effort for100ms, after removing initial baseline.
            shifts=[]
            for delta,threshold in((fk,.02),(track,.03),(load,1.)):
                centered=delta-np.mean(delta[baseline],axis=0)
                signal=np.max(np.abs(centered),axis=1)>=threshold
                streak=np.convolve(signal.astype(int),np.ones(20,dtype=int),'valid')>=20 if len(signal)>=20 else []
                starts=np.flatnonzero(streak)
                shifts.append(float(grid[int(starts[0])+19])if len(starts)else None)
            record=dict(family=key[0],seed=key[1],scene=family,free_episode=free['id'],wall_episode=wall['id'],
                raw_hz=200,time_basis='seconds from first recorded ADVANCE sample independently in each run',common_end_s=float(duration),
                initial_fk_x_difference_LR_m=(b['fk'][0,:,0]-a['fk'][0,:,0]).tolist(),
                maximum_command_reference_difference_rad=float(np.max(np.abs(commands))),
                reference_divergence_0_005rad_100ms_s=float(grid[int(cmd_streak[0])+19])if len(cmd_streak)else None,
                sustained_fk_departure_s=shifts[0],sustained_tracking_departure_s=shifts[1],sustained_effort_departure_s=shifts[2],
                exact_physical_constraint_onset_certified=False,interpretation='Observed paired difference; precontact state differences and controller mediation remain possible',
                native_contact_wall_time_s=None)
            tag=f'{len(pairs):02d}_{family}'
            np.savez_compressed(out/(tag+'.npz'),time_s=grid,fk_difference=fk,tracking_difference=track,effort_difference=load,reference_difference=commands)
            fig,axes=plt.subplots(4,1,figsize=(10,8),sharex=True)
            for ax,delta,label in zip(axes,(fk,track,load,commands),('Wall - no-wall FK progress (m)','Tracking RMS difference (rad)','Mean |effort| difference (Nm)','Upper reference difference (rad)')):
                ax.plot(grid,delta);ax.axhline(0,color='k',lw=.5);ax.set_ylabel(label);ax.grid(alpha=.25)
            axes[-1].set_xlabel('Seconds from first ADVANCE sample; actual common valid history only')
            fig.suptitle(f'{key[0]} seed{key[1]} {family}: observed differences, not a contact certificate');fig.tight_layout()
            fig.savefig(out/(tag+'.png'),dpi=140);plt.close(fig)
            record['figure']=str(out/(tag+'.png'));pairs.append(record)
    failures=[]
    for i in cat:
        if i['scene_family']not in('S3','S4'):continue
        p=Path(i['run']);s=p/'standing_result.json'
        if not s.exists():continue
        r=read(s);contact=read(p/'native_contact_audit.json')if(p/'native_contact_audit.json').exists()else{}
        failures.append(dict(id=i['id'],scene=i['scene_family'],physical_config_id=i['physical_config_id'],
            status=r.get('physical_error')or r.get('technical_incomplete_reason')or 'MOTION_PROGRAM_COMPLETED_CHECK_REFERENCE_SEPARATELY',
            native_steps=r.get('native_steps'),reported_native_contact_points=contact.get('reported_contact_points'),
            confirmed_native_deep_contact=bool(contact.get('violations')),minimum_native_ground_support_m=contact.get('minimum_native_ground_support_m'),
            unknown_outer_envelope_is_not_confirmed_penetration=r.get('physical_error')=='OUTER_ENVELOPE_INTERIOR_OVERLAP_UNKNOWN',
            source_sha256=sha(s)))
    write(out/'PAIRED_200HZ_RESPONSE_AUDIT.json',dict(pairs=pairs,observed_thresholds=dict(fk_m=.02,tracking_rad=.03,effort_Nm=1.,persistence_s=.1),
        threshold_not_used_for_label_or_control=True,test_confirmation_opened=False,raw_trial_mutated=False))
    write(out/'S3_S4_FAILURE_AUDIT.json',dict(rows=failures,statuses=dict(Counter(r['status']for r in failures)),guard_relaxed=False))
    print(dict(matched_pairs=len(pairs),S3_S4_actual_records=len(failures)),flush=True)


if __name__=='__main__':main()

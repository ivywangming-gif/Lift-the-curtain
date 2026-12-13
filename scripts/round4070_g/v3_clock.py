"""Offline audit of equal-clock evidence, with zero use of post-release samples."""
from pathlib import Path
import sys
import numpy as np
from v3_features import OUT,read,write,INHERITED,locate
from v3_manifest import table

def timing(names,dst):
    rows=[];pairs=[];dst.mkdir(exist_ok=True,parents=True)
    controls={'s4_v3':'s1_final_v3','paired_s4_v3':'s1_final_v3','s5_v3':'s1_final_v3','s6_v3':'s1_final_v3','repeat_s6_v3':'s1_final_v3'}
    for name in names:
        d=OUT/name
        if not (d/'timing.json').exists() or not (d/'interaction.json').exists():continue
        t=read(d/'timing.json');p=read(d/'interaction.json');s=dict(np.load(d/'signals.npz'))
        meta=read(locate(name)/'recovery_metrics.json');band=p.get('first_2mm_s');force=t['first_rigid_s']
        r={k:t[k] for k in ['id','controller_end','samples','n200','last_20hz_s','cutoff_s','first_risk','first_rigid_s','last_rigid_s','separated_s','remaining_200hz_ticks']}
        r.update(response_s=meta['first_response_s'],reverse_s=meta['reverse_s'],rigid_20hz=t['rigid_frames'],
                 near_wall_2mm_s=band,first_near_hand_s=min([u for u in p.get('first_near',[]) if u] or [None]),
                 near_2mm_20hz=int((s['time'][::10]>=band-1.e-7).sum()) if band else None,
                 force_to_reversal_ms=1000*(t['cutoff_s']-force) if force else None,
                 force_after_reversal_ms=1000*(t['last_rigid_s']-t['cutoff_s']) if force else None,
                 terminal_phase=meta['terminal_phase'],recovery=meta['new_kinematic_recovery'],
                 max_root_shift_mm=meta['max_post_retract_translation_mm'])
        for h,side in enumerate(['L','R']):
            for k in ('ref_fraction','peak_forward_mm','rms_peak','effort_peak','residual_peak','velocity_last20','velocity_last200','peak_qdot_arm'):
                r[side+'_'+k]=t[k][h]
            r[side+'_max_forward_mps']=float(s['velocity'][:,h].max())
            if p['contact_checked']:
                for k in ('near_ticks','hand_local_dx_mm'):r[side+'_'+k]=p[k][h]
        for shift in [0,2,5]:
            slot=s['time'][shift::10];r[f'force_slots_{shift*5+5}ms']=int((slot>=force-1.e-7).sum()) if force else None
            r[f'nearwall_slots_{shift*5+5}ms']=int((slot>=band-1.e-7).sum()) if band else None
        rows.append(r)
        match=controls.get(name)
        if name[:2] in ['a_','b_','c_','d_'] and name[2:] in ('S4','S5','S6','H5'):match=name[:2]+('S2' if name[2:]=='H5' else 'S1')
        if not match or not (OUT/match/'signals.npz').exists():continue
        m=dict(np.load(OUT/match/'signals.npz'));n=min(len(m['time']),len(s['time']))
        assert np.array_equal(s['time'][:n],m['time'][:n])
        for shift in (0,2,5):
            sample=np.arange(shift,n,10);tm=s['time'][sample];j=sample[-1]
            data=dict(id=name,control=match,offset_ms=shift*5+5,common_frames=len(sample),last_s=tm[-1],
                      post_2mm_frames=int((tm>=band-1.e-7).sum()) if band else None,
                      post_force_frames=int((tm>=force-1.e-7).sum()) if force else None,
                      lead_ms=1000*(t['cutoff_s']-tm[-1]))
            for k in ('velocity','rms','effort','residual','fk','qdot','q_cmd'):
                diff=s[k][sample]-m[k][sample];early=tm<14.40
                data[k+'_pre_max_abs']=float(abs(diff[early]).max());data[k+'_last_max_abs']=float(abs(diff[-1]).max())
                for key,arr in [('wall',s),('free',m)]:
                    if k in ('velocity','rms','effort','residual'):
                        for h,side in enumerate('LR'):data[f'{key}_{k}_{side}']=arr[k][j,h]
            pairs.append(data)
    table(dst/'timing.csv',rows);table(dst/'paired_signals.csv',pairs)
    for r in pairs:
        if r['offset_ms']==5:print(r['id'],r['post_2mm_frames'],'vx matched',np.round([r['wall_velocity_L'],r['free_velocity_L']],4),'max dq gap',round(r['qdot_last_max_abs'],4),'early',round(r['qdot_pre_max_abs'],6))
    return rows,pairs
if __name__=='__main__':timing(INHERITED+[p.name for p in OUT.iterdir() if p.is_dir() and p.name not in INHERITED],Path(sys.argv[1]))

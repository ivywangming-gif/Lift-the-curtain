"""Offline decomposition, never imported by the Native controller."""
import argparse
from pathlib import Path

import numpy as np
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
from run_sim5090_v1 import read,write,sha


def events(run):
    m=read(run/'recovery_metrics.json')
    x=dict(np.load(run/'control_50hz.npz'))
    d=dict(np.load(run/'standing_trace.npz'))
    t=x['t']
    u=d['time_s']
    norm=lambda a:np.linalg.norm(a,axis=-1)
    start=m['start_s']
    end=m['stop_phase_s']
    final=m['settle_s']
    stop=m['final_recovery_sample_s']
    active=(u>=start)&(u<=stop)
    initial=np.flatnonzero(t>=start)[0]
    index=np.searchsorted(u,start)
    report=dict(provenance={f:sha(run/f) for f in ('control_50hz.npz','standing_trace.npz')},
                units='m, s, rad, N for net rigid sensor only',
                initial_palm_x=d['palm'][index,:,0].tolist(),
                hand_net_normal_intervals=None,phases={})
    if 'hand_net_normal_force_w' in d:
        report['hand_net_normal_intervals']=[]
        for f in norm(d['hand_net_normal_force_w']).T:
            ix=np.flatnonzero(active&(f>.1))
            groups=np.split(ix,np.where(np.diff(ix)>1)[0]+1) if ix.size else []
            report['hand_net_normal_intervals'].append([
                dict(first=float(u[g[0]]),last=float(u[g[-1]]),ticks=len(g),
                     peak_N=float(f[g].max()),integral_Ns=float(f[g].sum()*.005))
                for g in groups])
    upper=np.abs(x['q'][:,15:]-x['q'][initial,15:]).reshape(-1,2,7)
    error=abs(x['q'][:,15:]-x['previous_cmd'][:,15:]).reshape(-1,2,7)
    diff=lambda v:abs(np.diff(v,axis=0,prepend=v[:1]))
    def peak(data,mask):
        i,j=np.unravel_index(np.argmax(data[mask]),data[mask].shape)
        k=np.flatnonzero(mask)[i]
        return dict(value=float(data[k,j]),time=float(t[k]),
                    name=OFFICIAL_POLICY_JOINT_ORDER[(15 if data.shape[1]==14 else 0)+j])
    for phase,left,right in [('loading',start,end),('unload',end,final),
                             ('settling',final,stop+.001),('tail',stop-1.,stop+.001)]:
        mask=(t>=left)&(t<right)
        if not mask.any():continue
        ds=(u>=left)&(u<right)
        report['phases'][phase]=dict(
            arm_excursion_max={group:upper[mask][:,:,sl].max(axis=(0,2)).tolist()
                               for group,sl in [('shoulder',slice(0,3)),('elbow',slice(3,4)),('wrist',slice(4,7))]},
            arm_error_max=peak(error.reshape(len(t),14),mask),
            arm_target_gap=peak(abs(x['cmd'][:,15:]-x['ref']-x['residual']),mask),
            upper_residual_jump=peak(diff(x['residual']),mask),
            lower_target_jump=peak(diff(x['cmd'][:,:15]),mask),
            true_root_speed_peak=float(norm(d['root'][ds,7:10]).max()),
            world_hand_peak=float(norm(d['hand_link_velocity'][ds]).max()))
    if (run/'geometry_audit_states/index.json').is_file():
        peak=-np.inf
        far=-np.inf
        initial_surface=None
        for chunk in read(run/'geometry_audit_states/index.json')['chunks']:
            file=run/'geometry_audit_states'/Path(chunk['path']).name
            assert sha(file)==chunk['sha256']
            with np.load(file) as z:
                keep=(z['time_s']>=start)&(z['time_s']<=stop)
                if not keep.any():continue
                coords=z['positions'][keep,:,0]
                if initial_surface is None:initial_surface=coords[0]
                peak=max(peak,float((coords-initial_surface).max()))
                far=max(far,float(coords.max()))
        report.update(peak_nodal_forward_displacement_m=peak,
                      peak_nodal_world_x_m=far,
                      cloth_scope='Max x, all recorded nodes during probe and return; no attribution of contact force')
    write(run/'interaction_events.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs',nargs='+',type=Path)
    for run in p.parse_args().runs:
        r=events(run)
        print(run, r.get('peak_nodal_forward_displacement_m'),r['phases']['settling']['arm_error_max'])

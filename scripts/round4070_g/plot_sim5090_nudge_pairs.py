"""Paired saved-physics trajectories aligned at actual body advance."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read

REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'
result=read(REP/'NUDGE_SKILL_ACTUAL_RESULTS.json')
target=REP/'NUDGE_FIGURES';target.mkdir(exist_ok=True)
for pair in result['matched_direct_nudge_comparisons']:
    fig,axes=plt.subplots(3,1,figsize=(11,8.5),sharex=True)
    for method in ['nudge','direct']:
        row=pair[method];run=OUT/'ordinary_skills_queue'/row['episode']
        trace=dict(np.load(run/'standing_trace.npz'))
        nudge=np.flatnonzero(trace['phase']=='nudge')
        if not len(nudge):continue
        after=np.flatnonzero((np.arange(len(trace['phase']))>nudge[-1])&(trace['phase']=='normal_pass_tap'))
        if not len(after):continue
        origin=float(trace['time_s'][after[0]])
        audits=[r for r in result['trials']if r['id']==row['episode']][0]
        records=read(audits['interaction_release_audit']['path'])['records']
        t=np.array([r['time_s']for r in records])-origin
        axes[0].plot(t,[r['all_body_min_x_m']-.72 for r in records],label=method)
        axes[1].plot(t,[bool(r['near_5cm_native_envelope'])for r in records],label=method,alpha=.7)
        chunks=[dict(np.load(f))for f in sorted((run/'cloth_guard_200hz').glob('chunk*.npz'))]
        axes[2].plot(np.concatenate([r['time_s']for r in chunks])-origin,np.concatenate([r['speed_mps']for r in chunks]),label=method,alpha=.7,lw=.6)
    axes[0].axhline(.1,color='black',ls='--',lw=.8,label='All-body plane +10cm')
    axes[2].axhline(5,color='red',ls='--',lw=.8,label='Unchanged native guard')
    for ax,label in zip(axes,['Rear-most body X\nrelative to plane (m)','Body-cloth proximity\nwithin 5cm (10Hz)','Max cloth node speed\n(200Hz, m/s)']):
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(loc='upper left');ax.set_xlim(left=-5)
    axes[-1].set_xlabel('Time from actual post-nudge body-advance phase (s)')
    fig.suptitle(pair['pair']+' : one paired condition, descriptive only')
    fig.tight_layout();fig.savefig(target/('PAIR_'+pair['pair']+'.png'),dpi=160);plt.close(fig)
print(target)

run=OUT/'ordinary_skills_queue/ordinary_v43_knee_w155_rgbd_right_nudge_s7362'
if (run/'ordinary_skill_result.json').exists():
    from lift_curtain.control.falcon_contract import ISAACLAB_JOINT_ORDER
    raw=[dict(np.load(f))for f in sorted((run/'proprio_200hz').glob('chunk*.npz'))]
    a={k:np.concatenate([r[k]for r in raw])for k in raw[0]};j=ISAACLAB_JOINT_ORDER.index('left_ankle_roll_joint')
    t=a['time'];keep=t>=t[-1]-.3;q=a['q'][:,0,j];dq=a['qdot'][:,0,j];fd=np.r_[np.nan,np.diff(q)/np.diff(t)]
    fig,axes=plt.subplots(3,1,figsize=(10,7.5),sharex=True)
    axes[0].plot(t[keep],dq[keep],label='Native joint velocity');axes[0].plot(t[keep],fd[keep],label='5ms position difference');axes[0].axhline(37*1.01,color='red',ls='--',label='Existing protection threshold')
    axes[1].plot(t[keep],q[keep],label='Encoder q');axes[1].plot(t[keep],a['q_cmd'][keep,0,j],label='PD q_cmd')
    axes[2].plot(t[keep],a['effort'][keep,0,j],label='Applied ankle torque')
    for ax,label in zip(axes,['Angular speed (rad/s)','Joint position (rad)','Applied torque (Nm)']):ax.set_ylabel(label);ax.legend(loc='upper left');ax.grid(alpha=.2)
    axes[-1].set_xlabel('Actual simulation time (s)')
    fig.suptitle('1.55m run: left ankle roll guard at gait start; no cloth contact yet')
    fig.tight_layout();fig.savefig(target/'WIDTH155_ANKLE_NATIVE_EVENT.png',dpi=170);plt.close(fig)

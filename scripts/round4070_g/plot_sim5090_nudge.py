"""Scientific plots of saved native histories; no new observations or labels."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read
REP=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1';figs=REP/'NUDGE_FIGURES';figs.mkdir(exist_ok=True)

fig,axes=plt.subplots(1,2,figsize=(12,4.6))
for h,side in [(0,'right'),(1,'left')]:
 run=OUT/'ordinary_skills_queue'/('ordinary_v40_empty_'+side+'_s7362');a=dict(np.load(run/'standing_trace.npz'));mask=a['phase']=='nudge';root=a['root'];rot=Rotation.from_quat(root[:,[4,5,6,3]]).as_matrix();local=np.einsum('tji,thj->thi',rot,a['tip']-root[:,:3,None].transpose(0,2,1));v=local[mask,h];v-=v[0];t=a['time_s'][mask];t-=t[0]
 axes[0].plot(t,100*v[:,0],label=('Left hand / right task'if h==0 else'Right hand / left task'));axes[1].plot(t,100*v[:,1],label=side+' passage task')
for ax,label in zip(axes,['Actual forward travel in pelvis frame (cm)','Actual lateral travel in pelvis frame (cm)']):ax.set(xlabel='Time after actual nudge start (s)',ylabel=label);ax.grid(alpha=.25);ax.legend()
fig.suptitle('Original FALCON + bounded task-space IK: real mirrored empty-channel motion');fig.tight_layout();fig.savefig(figs/'EMPTY_MIRROR_WORKSPACE.png',dpi=170);plt.close(fig)
fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
run=OUT/'ordinary_skills_queue/ordinary_v42_long_rgbd_right_nudge_s7362';chunks=[dict(np.load(f))for f in sorted((run/'cloth_guard_200hz').glob('chunk*.npz'))];v={k:np.concatenate([c[k]for c in chunks])for k in chunks[0]}
for ax,key,limit,label in zip(axes[:3],['speed_mps','stretch','drift_top_m'],[5.,3.,.02],['Max native node speed (m/s)','Max neighbour edge stretch ratio','Top attachment drift (m)']):
 ax.plot(v['time_s'],v[key],lw=.7,label='Unfiltered native 200Hz');ax.axhline(limit,color='r',ls='--',label='Preserved safety threshold');ax.set(ylabel=label);ax.grid(alpha=.25);ax.legend(loc='upper left')
gap=np.minimum.reduce([v[k]for k in ['hand_left_node_aabb_gap_m','hand_right_node_aabb_gap_m','other_body_node_aabb_gap_m']]);axes[-1].plot(v['time_s'],gap,label='Min node to body-local native AABB gap');axes[-1].axhline(.05,color='grey',ls='--',label='5cm proximity diagnostic, not contact callback');axes[-1].set_ylabel('Node-body AABB gap (m)');axes[-1].grid(alpha=.25);axes[-1].legend(loc='upper left')
axes[-1].set_xlabel('Actual simulation time (s)');fig.suptitle('Long curtain physical stop: speed, not stretch/attachment drift');fig.tight_layout();fig.savefig(figs/'LONG_CURTAIN_NATIVE_GUARD_TRIGGER.png',dpi=170);plt.close(fig)
print(figs)

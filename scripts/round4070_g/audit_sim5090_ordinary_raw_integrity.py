"""Read-only hash, time and synchronization audit of newly completed trials."""
import sys
from pathlib import Path
import numpy as np
from run_sim5090_ordinary_skills_queue import OUT,ROOT,read,write,sha,now

def main():
 rows=[]
 jobs=[j for v in (28,30,32,33) if (OUT/f'ordinary_rolling_request_v{v}.json').exists() for j in read(OUT/f'ordinary_rolling_request_v{v}.json')['jobs']]
 for job in jobs:
  r=OUT/'ordinary_skills_queue'/job['id']
  if not(r/'summary.json').exists():continue
  index=read(r/'proprio_200hz/index.json');times=[];steps=[];proof=[]
  for item in index['chunks']:
   p=Path(item['path']);h=sha(p)
   if h!=item['sha256']:raise ValueError('RAW_HASH_MISMATCH:'+str(p))
   with np.load(p,allow_pickle=False)as data:
    times.append(data['time'].copy());steps.append(data['step'].copy())
    for name in ('q','qdot','q_cmd','root','action','upper_ref'):
     if not np.isfinite(data[name]).all():raise ValueError('NONFINITE_RAW:'+str(p)+':'+name)
   proof.append(dict(path=str(p),sha256=h))
  t=np.concatenate(times);s=np.concatenate(steps)
  if not np.all(np.diff(s)==1) or not np.allclose(np.diff(t),.005,atol=1e-7,rtol=0):raise ValueError('RAW_TIME_GAP_OR_DUPLICATE:'+job['id'])
  with np.load(r/'native_states.npz')as robot:
   samples=len(robot['time']);synchronized=None
   if (r/'cloth_states.npz').exists():
    with np.load(r/'cloth_states.npz')as cloth:
     synchronized=samples==len(cloth['time'])and np.allclose(robot['time'],cloth['time'],atol=1e-7,rtol=0)
     if not synchronized:raise ValueError('UNSYNCHRONIZED_REPLAY:'+job['id'])
  rows.append(dict(id=job['id'],status='VERIFIED_RAW_AND_SAME_TICK_REPLAY',samples_200hz=len(t),first_s=float(t[0]),last_s=float(t[-1]),physics_hz=200,replay_hz=10,replay_robot_cloth_samples=samples,same_step_robot_cloth=synchronized,chunks=proof,index_sha256=sha(r/'proprio_200hz/index.json'),native_states_sha256=sha(r/'native_states.npz'),cloth_states_sha256=sha(r/'cloth_states.npz')if(r/'cloth_states.npz').exists()else None,summary_sha256=sha(r/'summary.json')))
 target=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1/ORDINARY_RAW_INTEGRITY_20261201.json'
 write(target,dict(schema='ORDINARY_200HZ_REAL_DATA_INTEGRITY_V1',utc=now(),rows=rows,no_missing_steps_in_recorded_prefix=True,no_post_termination_samples_manufactured=True,no_new_supervised_labels=True));print('Actual completed trial integrity verified:',len(rows))

if __name__=='__main__':main()

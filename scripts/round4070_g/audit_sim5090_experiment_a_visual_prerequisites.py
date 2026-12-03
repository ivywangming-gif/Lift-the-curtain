"""Paired offline diagnosis on saved onboard frames, never new observations."""
import time
import numpy as np
from run_sim5090_core_v4_experiment_a import A,ROOT,REV,read,write,sha,queue
from sim5090_expa_robust_plane import visible_plane as consensus
from sim5090_standing_surface import visible_plane as original


def audit():
    rows=[]
    for item in read(A/'CATALOG.json')['jobs']:
        if item['protocol_revision']!=REV or item['scene_family']not in('S7','S8')or item.get('initialization_adapter'):continue
        files=sorted((ROOT/item['run']/'rgbd_frames').glob('*.npz'))
        if not files:continue
        for p in [files[k]for k in sorted({0,len(files)//2,len(files)-1})]:
            with np.load(p,allow_pickle=False)as z:
                args=[z[k]for k in('depth_m','intrinsic','camera_to_robot','mask')]
                old=original(*args);start=time.perf_counter();new=consensus(*args);elapsed=time.perf_counter()-start
                row=dict(episode_id=item['id'],scene_family=item['scene_family'],source_frame=str(p),
                    source_sha256=sha(p),physics_step=int(z['physics_step']),simulation_time_s=float(z['simulation_time_s']),
                    original_accepted=old is not None,candidate_accepted=new is not None,
                    candidate_processing_ms=elapsed*1000,offline_only=True,truth_used=False)
                if new is not None:
                    row.update(candidate_plane={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in new.items()})
                rows.append(row)
    record=dict(schema='EXPA_FRAGMENTED_MASK_INITIALIZATION_ADAPTER_V1',utc=queue.now(),
        adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1',rows=rows,
        source_sha256=sha(ROOT/'scripts/round4070_g/sim5090_expa_robust_plane.py'),
        action_protocol_unchanged=REV,physical_protections_unchanged=True,
        existing_runs_and_protocols_preserved=True,new_native_task_ids_required=True,
        scope='Saved RGB-D/encoder-extrinsic/mask data only. Successful offline fits are not physical validation or a reference label.')
    write(A/'FRAGMENTED_MASK_ADAPTER_V1.json',record)
    print({k:record[k]for k in('schema','adapter','source_sha256')},'paired_frames',len(rows),
          'original_ok',sum(r['original_accepted']for r in rows),'candidate_ok',sum(r['candidate_accepted']for r in rows))
    return record


if __name__=='__main__':audit()

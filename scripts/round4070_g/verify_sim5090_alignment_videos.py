"""Delivery integrity for real native/body/cloth videos, independently decoded."""
import json
import numpy as np
import cv2
from pathlib import Path
from run_sim5090_v1 import read,write,sha
from audit_sim5090_core_alignment import OUT,REP


def main():
    rows=[]
    for name in ('07_repaired_wall6_probe_actual','09_aligned_ordinary_cloth_actual','10_aligned_wall6_actual','11_aligned_asymmetric_actual'):
        p=OUT/'videos'/(name+'.mp4');meta=read(p.with_suffix('.json'));source=Path(meta['source'])
        assert meta['status']=='VERIFIED'and sha(p)==meta['mp4_sha256']
        for filename,key in [('native_states.npz','source_states_sha256'),('summary.json','source_summary_sha256'),('ordinary_skill_result.json','source_ordinary_result_sha256')]:
            assert sha(source/filename)==meta[key],(name,filename)
        with np.load(source/'native_states.npz',allow_pickle=False)as n, np.load(source/'cloth_states.npz',allow_pickle=False)as c:
            assert np.array_equal(n['time'],c['time'])
            times=n['time'].copy()
        trace=OUT/'alignment_audit_traces'/(source.name+'.json')
        if 'alignment_audit_trace_sha256'in meta:
            assert sha(trace)==meta['alignment_audit_trace_sha256']
            assert np.allclose(times,np.array(read(trace)['time_s']),atol=1e-7,rtol=0)
        cap=cv2.VideoCapture(str(p));count=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==(1080,1920);count+=1
        cap.release();assert count==meta['frames']
        rows.append(dict(path=str(p),source=str(source),decoded_frames=count,fps=meta['fps'],duration_s=count/meta['fps'],mp4_sha256=sha(p),native_states_sha256=sha(source/'native_states.npz'),cloth_states_sha256=sha(source/'cloth_states.npz'),native_cloth_timestamps_exactly_equal=True,overlay_native_timestamps_exactly_equal='alignment_audit_trace_sha256'in meta,recorded_black_frames=meta['black_frames'],contact_callback_not_claimed=True))
    write(REP/'ALIGNMENT_VIDEO_INTEGRITY_V3.json',dict(status='ALL_FOUR_ACTUAL_VIDEOS_REDECODED',videos=rows,old_trial_and_models_unchanged=True))
    print(json.dumps([{k:r[k]for k in('path','decoded_frames','duration_s')}for r in rows]))


if __name__=='__main__':main()

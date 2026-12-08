"""Recorded-state diagnostics and exact latest-calibrated-model video sources."""
import os,sys,subprocess,time,copy,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'scripts/round4070_g')]
from run_sim5090_expa_r5 import D,BASE,read,write,sha,catalog,queue
from audit_sim5090_r2m_probe_quality import ERRORS
from audit_sim5090_r2m_quality_mechanisms import read_geometry
Q=D/'r2m_final_v1/quality_repair_v2';OUT=Q/'videos'

def verify(output):
    import cv2
    cap=cv2.VideoCapture(str(output));n=0;minimum=255.;shape=None
    while True:
        ok,frame=cap.read()
        if not ok:break
        n+=1;shape=list(frame.shape);minimum=min(minimum,float(frame.mean()))
    fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    if not n or fps<=0 or shape[:2]!=[1080,1920] or minimum<1:raise ValueError('VIDEO_FULL_DECODE_QA')
    return dict(status='VERIFIED',frames=n,fps=fps,duration_s=n/fps,decoded_shape=shape,minimum_mean_pixel=minimum,mp4_sha256=sha(output))

def diagnostic(eid):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    OUT.mkdir(parents=True,exist_ok=True);target=OUT/f'OFFLINE_REPLAY_{eid}.mp4'
    if target.with_suffix('.json').exists():return read(target.with_suffix('.json'))
    item=next(i for i in catalog() if i['id']==eid);run=Path(item['run']);case=read(Q/'diagnostics'/f'{eid}.json');a=case['audit']['start_s'];b=case['audit']['end_s'];pred=case['prediction']
    geo=read_geometry(run,a,b+8);times=geo['time_s'];plane=read(run/'effective_scene.json')['asset']['scene_config']['geometry']['center_x_m']
    with np.load(run/'standing_trace.npz') as z:trace={k:z[k].copy() for k in ('time_s','tip','phase','reference_local')}
    # Downsample real saved 200Hz states to 10Hz. No synthesized interpolation.
    ids=np.searchsorted(times,np.arange(times[0],times[-1]+1e-7,.1));ids=ids[ids<len(times)]
    fig=plt.figure(figsize=(19.2,10.8),dpi=100);writer=FFMpegWriter(fps=10,codec='libx264',extra_args=['-pix_fmt','yuv420p','-crf','22']);start=time.perf_counter()
    with writer.saving(fig,str(target),100):
      for j in ids:
        stamp=float(times[j]);fig.clear();side=fig.add_subplot(221);front=fig.add_subplot(222);depth=fig.add_subplot(223);prob=fig.add_subplot(224)
        nodes=geo['positions'][j];body=geo['body_pos'][j];r=int(np.searchsorted(trace['time_s'],stamp,side='right')-1);tip=trace['tip'][r]
        for ax,xindex in ((side,0),(front,1)):
            ax.scatter(nodes[:,xindex],nodes[:,2],s=2,c=(nodes[:,0]-plane)*100,cmap='coolwarm',vmin=-5,vmax=10,alpha=.55)
            ax.scatter(body[:,xindex],body[:,2],s=25,c='black',label='saved native body origins')
            for h,color in ((0,'green'),(1,'purple')):ax.scatter(tip[h,xindex],tip[h,2],s=70,c=color,label=('left' if h==0 else 'right')+' fixed tip')
            ax.set_ylim(0,2.1);ax.grid(alpha=.2);ax.set_ylabel('World height m')
        side.axvline(plane,color='gray',ls='--',label='initial outer plane');side.set_xlim(plane-.65,plane+.2);side.set_title('SIDE: measured body / cloth geometry')
        if case['wall'].get('front_x_m') is not None:side.axvline(case['wall']['front_x_m'],color='red',lw=4,label='native rigid wall front')
        front.set_xlim(-.9,.9);front.set_title('FRONT: true saved cloth deformation (color = depth cm)');front.legend(fontsize=7,loc='upper right')
        keep=(trace['time_s']>=a)&(trace['time_s']<=stamp)
        for h,name in enumerate(('left','right')):depth.plot(trace['time_s'][keep]-a,(trace['tip'][keep,h,0]-plane)*100,label=name)
        depth.set_xlim(0,times[-1]-a);depth.set_ylim(-18,14);depth.set_ylabel('Actual depth cm');depth.set_xlabel('Time since legal observation s');depth.legend();depth.grid(alpha=.2)
        pt=np.array(pred['time']);keep=pt<=stamp;prob.plot(pt[keep]-a,np.array(pred['p_trav'])[keep],label='latest177 model: OFFLINE probability');prob.axhline(.5,color='gray',ls='--');prob.axvline(b-a,color='red',ls=':',label='saved legal cutoff')
        prob.set_xlim(0,times[-1]-a);prob.set_ylim(0,1);prob.legend(fontsize=8);prob.set_xlabel('Time since legal observation s');prob.grid(alpha=.2)
        fig.suptitle(f'OFFLINE REPLAY — recorded geometry, not new physics or online control\n{eid}\nsource time {stamp:.3f}s | phase {trace["phase"][r]} | post-hoc independent truth: {"B" if item["scene_family"]=="S6" else "P"}',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.90));writer.grab_frame()
    plt.close(fig);proof=verify(target);proof.update(source_episode=eid,path=str(target),robot_trace_sha256=sha(run/'standing_trace.npz'),prediction_source_sha256=sha(Q/'diagnostics'/f'{eid}.json'),offline_replay=True,physics_reexecuted=False,source_hz=200,output_hz=10,interpolated_frames=False,render_wall_s=time.perf_counter()-start,style='scientific measured-geometry diagnostic; not a photoreal camera video')
    write(target.with_suffix('.json'),proof);return proof

def _latest_scene(scene,rr,target_sha,revision=''):
    candidates=[]
    for r in rr:
        if r['scene']!=scene or not r['task_success']:continue
        tr=read(Path(r['run'])/'online_decision_trace.json');fit=tr.get('fit') or {}
        if fit.get('checkpoint_sha256')==target_sha:candidates.append(r)
    if not candidates:raise ValueError('MISSING_LATEST_CALIBRATED_ACTUAL_SOURCE_'+scene)
    r=candidates[-1];source=Path(r['run']);output=OUT/f'{scene}_LATEST_CALIBRATED_129_{r["id"][-20:]}{revision}.mp4'
    if not output.with_suffix('.json').exists():
        with queue.queue_lock():
            ledger=read(BASE/'budget_ledger.json');eid='R2M_QUALITY_LATEST129_VIDEO_'+r['id']+revision
            if not any(e.get('event_id')==eid for e in ledger['events']):
                e=copy.deepcopy(ledger['events'][-1]);e.update(version=e['version']+1,event_id=eid,utc=queue.now(),additional_native_invocations=1,new_total_native_invocations=e['new_total_native_invocations']+1,additional_training_updates=0,queue_family='r2m_quality_latest129_video',authorization='2026-12-09 owner calibration repair request section11',reason='Exact saved latest calibrated checkpoint physical run; no new physics or altered trajectory');ledger['events'].append(e);write(BASE/'budget_ledger.json',ledger)
        with np.load(source/'native_states.npz') as z:end=float(z['time'][-1])
        with output.with_suffix('.render.log').open('a') as log:
            start=time.perf_counter();subprocess.run([sys.executable,'-u',str(ROOT/'scripts/round4070_g/render_sim5090_falcon_skills.py'),'--source',str(source),'--output',str(output),'--end-s',str(end),'--wall-limit-s','900','--online-diagnostic'],cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT,timeout=990,check=True)
        write(output.with_suffix('.timing.json'),dict(wall_s=time.perf_counter()-start,source=r['id']))
    p=read(output.with_suffix('.json'))
    if p.get('status')!='VERIFIED' or sha(output)!=p.get('mp4_sha256'):raise ValueError('NATIVE_REPLAY_QA')
    decoded=verify(output)
    if decoded['frames']!=p['frames']:raise ValueError('NATIVE_REPLAY_DECODE_FRAME_COUNT_MISMATCH')
    return dict(scene=scene,id=r['id'],path=str(output),source_checkpoint_sha256=target_sha,frames=p['frames'],duration_s=p['duration_s'],decode_qa=decoded,actual_online_run=True,presentation='Saved native robot AND deforming cloth, saved causal online predictions; 10Hz; no interpolation')

def latest_native():
    # This is reached only between physical tasks. A long-lived coordinator
    # may still have old imported queue functions; reload the finalized entry
    # once before its continuation, without interrupting or duplicating Kit.
    entry=Path(__file__).with_name('run_sim5090_r2m_quality_pipeline.py')
    if os.environ.get('R2M_QUALITY_PIPELINE_RUNTIME')=='1' and os.environ.get('R2M_QUALITY_CONTINUATION_SHA')!=sha(entry):
        cp=read(BASE/'ORDINARY_SKILLS_CHECKPOINT.json')
        if cp.get('worker_pid') or cp.get('current_job'):raise RuntimeError('CONTINUATION_RELOAD_REQUIRES_IDLE_BOUNDARY')
        env=queue.runtime_environment();env['R2M_QUALITY_CONTINUATION_SHA']=sha(entry)
        write(Q/'CONTINUATION_SOURCE_RELOAD.json',dict(utc=queue.now(),coordinator_pid=os.getpid(),entry=str(entry),source_sha256=sha(entry),physics_interrupted=False,reason='Load finalized docking and quality-collection revisions at an idle task boundary'))
        os.execve(sys.executable,[sys.executable,'-u',str(entry)],env)
    OUT.mkdir(parents=True,exist_ok=True);rr=read(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json')['rows'];target_sha='3d8b04bdc8acc48ca6e7c109ce61dc67cd72020852e81a38e5d4ff032a51ecc5';videos=[];failures=[]
    for scene in ('S1','S2','S4','S5','S6','S7'):
        try:videos.append(_latest_scene(scene,rr,target_sha))
        except (OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:failures.append(dict(scene=scene,error=repr(exc),unchanged_failure_not_automatically_retried=True))
        write(Q/'LATEST129_VIDEO_INDEX.json',dict(videos=videos,failures=failures))
    return videos

def overhead_wall_diagnostic():
    result=_latest_scene('S6',read(D/'r2m_final_v1/ONLINE_ACTUAL_RESULTS.json')['rows'],'3d8b04bdc8acc48ca6e7c109ce61dc67cd72020852e81a38e5d4ff032a51ecc5','_OVERHEAD_V2')
    result['visual_revision']='Overhead both hands replaces curtain-occluded opposite-side auxiliary camera; no physics change'
    write(Q/'LATEST129_OVERHEAD_VIDEO.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--native',action='store_true');a=ap.parse_args()
    if a.native:latest_native()
    else:
        records=[diagnostic(e) for e in ERRORS];write(Q/'CALIBRATION_DIAGNOSTIC_VIDEO_INDEX.json',dict(videos=records))

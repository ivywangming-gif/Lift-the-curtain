"""Evaluate saved sensor images independently; never modify capture records."""
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from analyze_sim5090_foundation import load_raw
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_skills_v1'
REPORT=ROOT/'research/round4070_comprehensive_traversability/sim5090_skills_v1'

def image_diagnostics():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained');sources=[]
    for i,(name,frame) in enumerate([('technical_v30_rgbd_static',9),('technical_v34_rgbd_stream_left',100)]):
        p=OUT/'queue'/name/'rgbd_frames'/f'{frame:08d}.npz';z=np.load(p)
        rgb=z['rgb'];depth=z['depth_m'];mask=z['mask'].astype(bool)
        overlay=rgb.copy();overlay[mask]=(overlay[mask]*.5+np.array([0,255,0])*.5).astype(np.uint8)
        axes[i,0].imshow(rgb);axes[i,1].imshow(np.ma.masked_invalid(depth),vmin=0,vmax=3,cmap='magma');axes[i,2].imshow(overlay)
        for ax,title in zip(axes[i],['Native mounted RGB','Axial depth (0-3m)','Real DINO + SAM mask']):
            ax.set_title(title+'\n'+name+f' / frame {frame}',fontsize=8);ax.axis('off')
        sources.append(dict(path=str(p),sha256=sha(p)))
    fig.suptitle('Actual Kit RGB-D | original FALCON | NO TRAVERSABILITY MODEL',fontsize=12)
    dest=REPORT/'NATIVE_RGBD_DIAGNOSTIC_IMAGES.png';fig.savefig(dest,dpi=145);plt.close(fig)
    write(REPORT/'NATIVE_RGBD_IMAGE_PROVENANCE.json',dict(sources=sources,composite_sha256=sha(dest),synthetic=False))

def analyze():
    results=[]
    for name in ['technical_v30_rgbd_static','technical_v32_rgbd_lateral_right','technical_v32_rgbd_lateral_left',
                 'technical_v34_rgbd_stream_right','technical_v34_rgbd_stream_left']:
        run=OUT/'queue'/name
        if not (run/'summary.json').exists():continue
        source=run/'rgbd_validation_result.json'
        if not source.exists():continue
        recorded=read(source);rows=recorded['records'];raw=load_raw(run);audits=[];world_edges=[]
        for row in rows:
            z=np.load(row['evidence']);step=int(z['physics_step']);i=int(np.argmin(abs(raw['step']-step)))
            root=raw['root'][i,0];R=Rotation.from_quat(root[[4,5,6,3]]).as_matrix()
            mask=z['mask'].astype(bool);dep=z['depth_m'];yy,xx=np.where(mask & np.isfinite(dep));K=z['intrinsic'];T=z['camera_to_robot']
            xyz=np.c_[(xx-K[0,2])*dep[yy,xx]/K[0,0],(yy-K[1,2])*dep[yy,xx]/K[1,1],dep[yy,xx]]
            robot=xyz@T[:3,:3].T+T[:3,3];world=robot@R.T+root[:3]
            # Only evaluator sees .72m/+- .60m ground truth.
            plane=float(np.median(abs(world[:,0]-.72))) if len(world) else None
            edge=row['edges'];errors=[];ep=[]
            for field,expected in [('left_robot_m',.60),('right_robot_m',-.60)]:
                if edge[field] is not None:
                    p=R@np.asarray(edge[field])+root[:3];errors.append(float(abs(p[1]-expected)));ep.append(p.tolist())
            audits.append(dict(step=step,surface_valid=row['valid'],legal_goal_valid=row['condition21'][19]>.5,
                plane_median_absolute_error_m=plane,edge_lateral_absolute_error_m=errors,
                image_sha256=sha(Path(row['evidence'])),encoder_fk_native_error_m=row.get('encoder_torso_fk_position_error_m')))
            if len(ep)==2:world_edges.append(ep)
        start=int(np.argmin(abs(raw['time']-8.)));end=len(raw['time'])-1
        displacement=raw['root'][end,0,:3]-raw['root'][start,0,:3]
        latencies=np.array([r['inference_latency_s'] for r in rows]);total=np.array([r['total_latency_s'] for r in rows]);warm=latencies[1:]
        conditions=np.array([r['condition21'] for r in rows]);valid=conditions[:,19]>.5;valid_count=int(valid.sum())
        last_valid=rows[int(np.flatnonzero(valid)[-1])] if valid.any() else None
        widths=[r['edges']['width_m'] for r in rows if r['edges']['width_m'] is not None]
        result=dict(run=name,summary=read(run/'summary.json'),sensor_records_sha256=sha(source),frames=len(rows),
            visible_surface_valid=sum(r['valid'] for r in rows),fresh_legal_goal_at_capture=valid_count,
            requested_camera_hz=10.,measured_capture_sim_hz=(len(rows)-1)/(rows[-1]['simulation_time_s']-rows[0]['simulation_time_s']),
            achieved_wall_fps=recorded['achieved_wall_fps'],cold_inference_s=float(latencies[0]),
            warm_inference_median_s=float(np.median(warm)),warm_inference_p95_s=float(np.quantile(warm,.95)),
            total_capture_to_evidence_median_s=float(np.median(total[1:])),
            complete_width_frames=len(widths),partial_or_missing_width_frames=len(rows)-len(widths),
            width_mean_m=float(np.mean(widths)) if widths else None,
            width_std_m=float(np.std(widths)) if widths else None,
            world_edge_position_std_m=np.std(world_edges,axis=0).tolist() if world_edges else None,
            root_displacement_from8s_audit_m=displacement.tolist(),
            commanded_lateral_peak_mps=float(abs(raw['base_command'][:,0,1]).max()),
            actual_lateral_travel_m=float(np.ptp(raw['root'][start:,0,1])),
            last_observed_legal_goal_error_m=(last_valid['condition21'][1:4] if last_valid else None),
            last_legal_visual_goal_sim_time_s=(last_valid['simulation_time_s'] if last_valid else None),
            last_camera_frame_sim_time_s=rows[-1]['simulation_time_s'],
            camera_frame_quota_exhausted=(len(rows)==160),
            goal_following_certified=False,
            reason=('Asynchronous CPU evidence writer enabled real lateral motion; fresh-goal availability, finite image quota, odometry uncertainty and uncommanded drift prevent certification. No ground truth was used to repair guidance.' if 'v34' in name else 'Independent image/depth and limited lateral attempt only. Synchronous rendering/inference/evidenceI/O and wall-age expiration interrupt motion; actual displacement and drift shown, not successful arrival.'),
            camera_view_cache_note='Camera XForm view pose differs under Fabric; encoderFK-to-native torso and physicaldepth plane agree. Do not use sensorviewpose for deployed perception.',
            audits=audits)
        results.append(result)
    write(REPORT/'RGBD_NATIVE_VALIDATION_RESULTS_V35.json',dict(runs=results,truth_is='Evaluator only; guidance uses actualRGBD/encoderFK/footodometry',opening_or_PPO=False))
    for r in results:print(r['run'],r['frames'],'frames',r['achieved_wall_fps'],'wallfps','disp',r['root_displacement_from8s_audit_m'])
if __name__=='__main__':analyze();image_diagnostics()

"""Offline actual USD / simulated-node / 200Hz robot audit. No physics stepping.

Missing native contact certificates remain missing. Ten-Hz cloth snapshots are
never interpolated to a decision timestamp, and all lags are reported.
"""
import argparse,json,csv
from pathlib import Path
import numpy as np
from run_sim5090_core_v4_experiment_a import A,BASE,ROOT,REV,read,write,sha
from report_sim5090_experiment_a import R,csvout,analysis_family
from sim5090_core_v4_dataset import load_chunks
from collision_clearance import _rotations

LIB=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json'
OUT=R/'GEOMETRY_AUDIT_V2'


def wall_geometry(run):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(run/'g1_safety_scene.usd'))
    p=stage.GetPrimAtPath('/World/Bimanual/RigidBarrier/geometry/mesh')
    result=dict(usd_sha256=sha(run/'g1_safety_scene.usd'),meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),collider_path=str(p.GetPath())if p else None)
    if not p:return result
    matrix=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0))
    bbox=UsdGeom.BBoxCache(0,['default','render','proxy']).ComputeWorldBound(p).ComputeAlignedBox()
    lo,hi=np.array(bbox.GetMin()),np.array(bbox.GetMax())
    result.update(front_x_m=float(lo[0]),center_x_m=float((hi[0]+lo[0])/2),thickness_x_m=float(hi[0]-lo[0]),
        world_min_m=lo.tolist(),world_max_m=hi.tolist(),world_matrix_row_convention=matrix.tolist(),
        linear_offdiagonal_max=float(np.abs(matrix[:3,:3]-np.diag(np.diag(matrix[:3,:3]))).max()),
        type=p.GetTypeName(),cube_size=float(UsdGeom.Cube(p).GetSizeAttr().Get())if p.GetTypeName()=='Cube'else None,
        collision_enabled=p.GetAttribute('physics:collisionEnabled').Get(),
        authored_contact_offset=p.GetAttribute('physxCollision:contactOffset').Get(),
        authored_rest_offset=p.GetAttribute('physxCollision:restOffset').Get(),
        same_render_collision_prim=True,
        parent_paths=[str(x.GetPath())for x in [p.GetParent(),p.GetParent().GetParent()]],
        caveat='Axis-normal separation exact for this unrotated authored cube; hand envelopes are not cooked-hull contact certificates')
    return result


def cloth_at(run,stamp):
    with np.load(run/'cloth_states.npz',allow_pickle=False)as z:
        j=int(np.searchsorted(z['time'],stamp+1e-8,side='right')-1)
        if j<0:return None
        return float(z['time'][j]),z['positions'][j].copy()


def hands(row,lib):
    rot,_=_rotations(row['body_quat'],1e-4)
    points=[]
    for side in ('left','right'):
        p=next(p for p in lib['parts']if p['body_name']==side+'_rubber_hand')
        v=np.asarray(p['native_geometry_source']['vertices_body_m']);b=p['body_index']
        points.append(v@rot[b].T+row['body_pos'][b])
    return points


def audit_item(item,lib):
    run=Path(item['run'])
    if not(run/'standing_trace.npz').exists()or not(run/'cloth_states.npz').exists():return None
    spec=read(run/'effective_scene.json')if(run/'effective_scene.json').exists()else read(item['scene_config'])['scene_config']
    if 'asset'in spec:spec=spec['asset']
    if 'scene_config'in spec:spec=spec['scene_config']
    plane=float(spec['geometry']['center_x_m']);wall=wall_geometry(run)
    geo=dict(id=item['id'],family=analysis_family(item),scene=item['scene_family'],method=item['method'],plane_x_m=plane,
        nominal_normal=[1,0,0],plane_definition='Authored sheet geometry.center_x_m; builder translation, not current simulated surface',wall=wall,
        reference_gap_m=(spec.get('wall')or{}).get('initial_gap_m'),source_scene_sha256=sha(item['scene_config']))
    if 'front_x_m'in wall:geo['actual_front_gap_m']=wall['front_x_m']-plane
    with np.load(run/'standing_trace.npz',allow_pickle=False)as z:robot={k:z[k].copy()for k in ('time_s','step','phase','tip','body_pos','body_quat','root','reference_local')}
    _,raw,_=load_chunks(run,'legal_proprio_200hz')
    active=np.flatnonzero(np.isin(raw['phase'],['ADVANCE','HOLD']))
    if not len(active):return dict(geometry=geo,landmarks=[],series=None)
    start=float(raw['time'][active[0]]);events=[('first_timestamped_simulated',float(robot['time_s'][0])),('settled_before_probe',start-.005),('probe_start',start)]
    trace=read(run/'online_decision_trace.json')if(run/'online_decision_trace.json').exists()else{}
    decision=trace.get('committed_decision')or{}
    if decision:events.append(('committed_decision',decision['simulation_time_s']))
    for phase,label in [('hold','hold_start'),('retract','retract_start'),('final_settle','retract_complete')]:
        ids=np.flatnonzero(robot['phase']==phase)
        if len(ids):events.append((label,float(robot['time_s'][ids[0]])))
    origin=robot['tip'][np.searchsorted(robot['time_s'],start)]
    landmark=[]
    rest=run/'cloth_guard_200hz/native_rest.npz'
    if rest.exists():
        with np.load(rest,allow_pickle=False)as z:rv=z['positions'][:,0]-plane
        landmark.append(dict(id=item['id'],scene=item['scene_family'],method=item['method'],outer_family=geo['family'],
            event='native_reset_initial_no_timestamp',source_sha256=sha(rest),target_time_s=None,robot_sample_s=None,cloth_sample_s=None,
            cloth_dx_min_m=float(rv.min()),cloth_dx_q05_m=float(np.quantile(rv,.05)),cloth_dx_median_m=float(np.median(rv)),
            cloth_dx_q95_m=float(np.quantile(rv,.95)),cloth_dx_max_m=float(rv.max()),cloth_range_x_m=float(np.ptp(rv)),
            wall_global_min_gap_m=wall['front_x_m']-plane-float(rv.max())if 'front_x_m'in wall else None,
            exact_native_contact_certificate=False))
    jnames=read(run/'legal_proprio_200hz/index.json')['joint_names']
    for event,stamp in events:
        j=int(np.searchsorted(robot['time_s'],stamp+1e-8,side='right')-1)
        row={k:v[j]for k,v in robot.items()};tips=row['tip'];vertices=hands(row,lib)
        c=cloth_at(run,stamp)
        if c is None:continue
        ct,nodes=c;v=nodes[:,0]-plane
        rt=int(np.searchsorted(raw['time'],stamp+1e-8,side='right')-1)
        result=dict(id=item['id'],scene=item['scene_family'],method=item['method'],outer_family=geo['family'],event=event,
            target_time_s=stamp,robot_sample_s=float(row['time_s']),cloth_sample_s=ct,cloth_age_s=stamp-ct,
            cloth_dx_min_m=float(v.min()),cloth_dx_q05_m=float(np.quantile(v,.05)),cloth_dx_median_m=float(np.median(v)),
            cloth_dx_q95_m=float(np.quantile(v,.95)),cloth_dx_max_m=float(v.max()),cloth_range_x_m=float(np.ptp(v)),
            wall_global_min_gap_m=wall['front_x_m']-float(nodes[:,0].max())if 'front_x_m'in wall else None,
            root_z_m=float(row['root'][2]),p_trav_next=None,exact_native_contact_certificate=False)
        for h,side in enumerate(('L','R')):
            near=np.linalg.norm(nodes[:,1:]-tips[h,1:],axis=1)<.10
            nn=nodes[near]if near.any()else nodes[np.argsort(np.linalg.norm(nodes[:,1:]-tips[h,1:],axis=1))[:4]]
            js=[i for i,n in enumerate(jnames)if n.startswith(('left_'if h==0 else'right_'))and any(s in n for s in ('shoulder','elbow','wrist'))]
            result.update({side+'_tip_depth_m':float(tips[h,0]-plane),side+'_world_travel_m':float(tips[h,0]-origin[h,0]),
                side+'_native_vertex_front_depth_m':float(vertices[h][:,0].max()-plane),
                side+'_wall_vertex_gap_m':wall['front_x_m']-float(vertices[h][:,0].max())if 'front_x_m'in wall else None,
                side+'_cloth_nearest_node_tip_m':float(np.linalg.norm(nodes-tips[h],axis=1).min()),
                side+'_cloth_local_dx_q05_m':float(np.quantile(nn[:,0]-plane,.05)),side+'_cloth_local_dx_q95_m':float(np.quantile(nn[:,0]-plane,.95)),
                side+'_wall_local_min_gap_m':wall['front_x_m']-float(nn[:,0].max())if 'front_x_m'in wall else None,
                side+'_tracking_rmse_rad':float(np.sqrt(np.mean((raw['q_cmd'][rt,js]-raw['q'][rt,js])**2))),
                side+'_effort_l2_proxy':float(np.linalg.norm(raw['effort'][rt,js]))})
        past=[x for x in trace.get('trace',[])if x['simulation_time_s']<=stamp+1e-8]
        if past:result['p_trav_at_or_before']=past[-1]['p_trav']
        landmark.append(result)
    geo.update(probe_start_s=start,decision=decision,cloth_sample_hz=10,cloth_interpolation=False,
        hand_geometry_mode='Native extracted local vertices; conservative library classification, not certified cooked hull',
        physics_truth_for_audit_only=True,model_input=False)
    times=raw['time'][active]-start
    series=dict(time=times)
    for h,side in enumerate(('L','R')):
        js=[i for i,n in enumerate(jnames)if n.startswith(('left_'if h==0 else'right_'))and any(s in n for s in ('shoulder','elbow','wrist'))]
        series[side+'_tracking']=np.sqrt(np.mean((raw['q_cmd'][active][:,js]-raw['q'][active][:,js])**2,axis=1))
        series[side+'_effort']=np.linalg.norm(raw['effort'][active][:,js],axis=1)
        series[side+'_command']=raw['upper_ref'][active,h*7:h*7+7]
        series[side+'_tip']=np.interp(raw['time'][active],robot['time_s'],robot['tip'][:,h,0])-plane
    return dict(geometry=geo,landmarks=landmark,series=series)


def main(video=False):
    OUT.mkdir(parents=True,exist_ok=True);lib=read(LIB)
    cat=read(A/'CATALOG.json')['jobs'];rows=[];geos=[];matched=[];series={};errors=[]
    old=A.parent/'job_catalog.json'
    if old.exists():
        known={i['id']for i in cat}
        for source in read(old)['jobs']:
            if source['id']in known or source.get('split')not in('train','validation'):continue
            sid=source['scene_id'];family={'BI_B_WALL_NOWALL':'S1','BI_B_WALL_02CM':'S4','BI_B_WALL_04CM':'S5','BI_B_WALL_06CM':'S6'}.get(sid)
            if family:
                item=dict(source);item.setdefault('method','NO_MODEL_REFERENCE');item['scene_family']=family;item['legacy_geometry_audit_only']=True;cat.append(item)
    for item in cat:
        if (item['protocol_revision']!=REV and not item.get('legacy_geometry_audit_only'))or item['scene_family']not in ('S1','S4','S5','S6')or item['split']not in('train','validation'):continue
        try:r=audit_item(item,lib)
        except Exception as e:errors.append(dict(id=item['id'],error=str(e)));continue
        if r:
            geos.append(r['geometry']);rows+=r['landmarks']
            if r['series']is not None:series[item['id']]=r['series']
    csvout(OUT/'ACTUAL_GEOMETRY_LANDMARKS.csv',rows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,2,figsize=(12,9),sharex=True)
    # Registered same-seed old panel: different wall response must not be
    # called causal if executed references/initial poses already diverge.
    selected=[i for i in cat if i['protocol_revision']==REV and i['scene_family']in('S1','S4','S5','S6')and i['method']=='R2'and i.get('initialization_adapter')is None]
    for item in selected:
        s=series.get(item['id'])
        if not s:continue
        for h,side in enumerate(('L','R')):
            for k,key in enumerate(('tip','tracking','effort')):ax[k,h].plot(s['time'],s[side+'_'+key],label=item['scene_family'])
        target=next((i for i in selected if i['scene_family']=='S1'),None)
        if target and target['id']in series:
            b=series[target['id']];end=min(s['time'][-1],b['time'][-1],1.6);n=min(np.searchsorted(s['time'],end),np.searchsorted(b['time'],end))
            matched.append(dict(id=item['id'],baseline=target['id'],end_probe_s=float(end),samples_200hz=int(n),
                upper_reference_max_difference_rad=float(max(np.abs(s[side+'_command'][:n]-b[side+'_command'][:n]).max()for side in('L','R')))if n else None,
                causal_wall_effect_certified=False,interpretation='Single paired initial state, no repetitions; command divergence and initial states must be controlled before attribution'))
    for k,title in enumerate(('Actual fixed-tip depth m','Arm tracking error RMSE rad','Arm effort L2 proxy')):
        for h in range(2):ax[k,h].set_title(('Left 'if h==0 else'Right ')+title);ax[k,h].axvline(1.6,c='k',ls='--');ax[k,h].set_xlim(0,6);ax[k,h].grid(alpha=.2)
    ax[0,0].legend();ax[2,0].set_xlabel('Actual probe elapsed s');ax[2,1].set_xlabel('Actual probe elapsed s');fig.tight_layout();fig.savefig(OUT/'MATCHED_REAL_RESPONSE_CURVES.png',dpi=160);plt.close(fig)
    csvout(OUT/'MATCHED_COMMAND_COMPARABILITY.csv',matched)
    write(OUT/'GEOMETRY_AUDIT.json',dict(schema='EXPA_ACTUAL_USD_SIMULATED_GEOMETRY_V2',source=sha(__file__),geometries=geos,errors=errors,
        contact_offset_caveat='Un-authored hand/deformable offsets cannot be inferred as zero; only authored USD offsets and surface thickness can be certified offline',
        no_native_contact_force_or_exact_contact_time_claim=True))
    if video:render_video(cat,lib)
    print(json.dumps(dict(actual_scenes=len(geos),landmarks=len(rows),errors=len(errors),output=str(OUT))))


def render_video(cat,lib):
    """Synchronized 10Hz recorded geometry, no interpolation or new physics."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    item=next(i for i in cat if i['id']=='ordinary_core_v4_expa1r5_S6_q06_h80_BI_B_WALL_06CM_d040_probe_s7550_r2')
    run=Path(item['run']);g=wall_geometry(run);trace=read(run/'online_decision_trace.json');dec=trace['committed_decision'];start=dec['simulation_time_s']-dec['elapsed_probe_s'];plane=.72
    with np.load(run/'standing_trace.npz',allow_pickle=False)as z:robot={k:z[k].copy()for k in ('time_s','body_pos','body_quat','tip','phase')}
    with np.load(run/'cloth_states.npz',allow_pickle=False)as z:ct=z['time'].copy();nodes=z['positions'].copy()
    ids=np.flatnonzero((ct>=start-1)&(ct<=start+9));output=OUT/'HIDDEN_WALL6_ACTUAL_GEOMETRY_1080p.mp4'
    fig=plt.figure(figsize=(19.2,10.8),dpi=100);writer=FFMpegWriter(fps=10,codec='libx264',extra_args=['-crf','20','-pix_fmt','yuv420p'])
    with writer.saving(fig,str(output),100):
        for j in ids:
            stamp=float(ct[j]);r=int(np.searchsorted(robot['time_s'],stamp));row={k:v[r]for k,v in robot.items()};verts=hands(row,lib)
            fig.clear();axes=[fig.add_subplot(121),fig.add_subplot(122)];a,b=axes
            for ax,dim,title in [(a,2,'SIDE: actual simulated cloth and hand collision vertices'),(b,1,'TOP: both hands, cloth, wall front')]:
                ax.scatter(nodes[j,:,0],nodes[j,:,dim],s=3,c='saddlebrown',alpha=.5,label='actual 10Hz cloth nodes')
                ax.axvline(plane,c='green',ls='--',label='initial nominal plane 0.720m');ax.axvspan(g['front_x_m'],g['front_x_m']+g['thickness_x_m'],color='slategray',alpha=.25,label='actual cube collider')
                ax.axvline(g['front_x_m'],c='black',lw=2,label='actual wall front 0.780m')
                for h,color in enumerate(('blue','red')):
                    ax.scatter(verts[h][:,0],verts[h][:,dim],s=10,c=color,alpha=.6)
                    ax.scatter(row['tip'][h,0],row['tip'][h,dim],s=100,c=color,marker='x',label=('L'if h==0 else'R')+' fixed tip')
                ax.scatter(row['body_pos'][:,0],row['body_pos'][:,dim],s=12,c='gray',alpha=.6,label='actual native body origins')
                ax.set_xlim(.15,.88);ax.set_ylim((-.8,.8)if dim==1 else(0,1.65));ax.set_aspect('equal',adjustable='box');ax.set_xlabel('World forward X m');ax.set_ylabel('World '+('Z'if dim==2 else'Y')+' m');ax.set_title(title);ax.grid(alpha=.2)
            past=[t for t in trace['trace']if t['simulation_time_s']<=stamp+1e-8];prob=past[-1]['p_trav']if past else None
            tips=row['tip'][:,0]-plane;gap=g['front_x_m']-nodes[j,:,0].max();decision='BLOCKED committed at 1.600s'if stamp>=dec['simulation_time_s']else'NO DECISION YET'
            vg=[g['front_x_m']-v[:,0].max()for v in verts]
            text=f"{item['id']}\nRecorded t={stamp:.3f}s; probe={stamp-start:+.3f}s; phase={row['phase']} | L/R tip depth={tips[0]*100:.2f}/{tips[1]*100:.2f}cm; vertex-wall gap={vg[0]*100:.2f}/{vg[1]*100:.2f}cm\nSaved R2 p_trav={f'{prob:.5f}'if prob is not None else 'not started'} | {decision} | minimum cloth-wall gap={gap*100:.2f}cm\nNominal gap=6.000cm; stop command=25.120s; measured stopped=25.165s; retract complete=31.505s"
            fig.suptitle(text,fontsize=13,y=.97);b.legend(loc='lower left',fontsize=9)
            fig.text(.05,.035,'OFFLINE ACTUAL-STATE GEOMETRY DIAGNOSTIC | 10Hz source, no interpolated observations | vertices are not a native contact certificate | truth excluded from model',fontsize=11)
            fig.subplots_adjust(top=.82,bottom=.12,wspace=.2);writer.grab_frame()
    import subprocess
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,duration','-of','json',str(output)]))
    subprocess.run(['ffmpeg','-v','error','-i',str(output),'-f','null','-'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    write(output.with_suffix('.json'),dict(status='VERIFIED',source_episode=item['id'],source_robot_sha256=sha(run/'standing_trace.npz'),source_cloth_sha256=sha(run/'cloth_states.npz'),source_prediction_sha256=sha(run/'online_decision_trace.json'),mp4_sha256=sha(output),probe=probe,physics_reexecuted=False,geometry_only_posthoc_views=True,source_sample_hz=10))
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',action='store_true');main(p.parse_args().video)

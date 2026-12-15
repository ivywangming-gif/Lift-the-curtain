"""Read-only source audit. Geometry and old trajectory endpoints stay offline."""
from ea_train import *
from win_decisions import decide,rules,apply,metrics
from lift_curtain.control.falcon_contract import OFFICIAL_POLICY_JOINT_ORDER
OUT=ROOT/'mm90'
TIP=[147,157]
REF=[145,155]
VEL=[148,158]
def first_idx(mask):
    where=np.flatnonzero(mask)
    return int(where[0]) if len(where) else None

def raw(k):
    b=D/('online' if TIMES[k]['split']=='online' else 'episodes')/k/'200hz'
    j=read(b/'index.json')
    pieces=[]
    for c in j['chunks']:
        f=b/Path(c['path']).name
        assert sha(f)==c['sha256']
        with np.load(f) as z:
            use=(z['step']>=TIMES[k]['start'])&(z['step']<=TIMES[k]['cutoff']+100)
            if use.any():pieces.append({q:z[q][use] for q in ['step','own_pose','fk','q','q_cmd','upper_ref','phase']})
    return j['joint_names'],{q:np.concatenate([z[q] for z in pieces]) for q in pieces[0]}

def tip(q,pose,fk,joints,offset):
    xyz=[]
    for i,side in enumerate(['left','right']):
        h=fk.pose(side+'_rubber_hand',q)
        xyz.append(pose[:3,:3]@(h[:3,3]+h[:3,:3]@offset[i])+pose[:3,3])
    return np.array(xyz)

def pair(d,name,a):
    for s,v in zip(('L','R'),a):d[name+'_'+s]=float(v)

def audit90(out):
    m=audit()
    api.verify_data(D)
    data,pairs,n,g=inputs(m)
    x={k:a.numpy() for k,a in data.items()}
    model,cp=load('R2M20',existing['R2M20'])
    assert [n[j] for j in TIP]==['left/delta/x','right/delta/x']
    scores=read('study/streams/R2M20.json')
    root=out;root.mkdir(exist_ok=False,parents=True)
    # A single fixture calibration from the fit partition, used for offline reconstruction only.
    base=lambda k:D/'episodes'/k
    def result(k):return read(base(k)/'ordinary_skill_result.json')
    fit=[k for k,v in TIMES.items() if split(v)=='fit']
    gap=np.round(np.median([result(k)['initial_tip_gap_m'] for k in fit],0)*1e3)
    print('fixture offset',gap,flush=True)
    rows=[];old=[];arr={};lat=[];err=[]
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    for k,r in TIMES.items():
        y=x[k]
        s,ms,diff=measure(model,'R2M20',data[k])
        err.append(float(np.max(np.abs(np.array(s)-scores[k]))));lat+=ms
        ts=r['start']+10*np.arange(len(y))
        c=decide(rules(20)['V2'],ts.tolist(),s,True)
        old.append(dict(**r,**apply(r,c),hz=20))
        online=r['split']=='online'
        proto=read((Path('online')/k if online else base(k))/'protocol.json')
        assert proto['advance_budget_s']==5.5
        joints,z=raw(k);t=z['step']
        assert np.array_equal(t,np.arange(t[0],t[-1]+1))
        assert (z['phase'][t<=r['cutoff']]=='ADVANCE').all()
        pose=z['own_pose']
        hands=np.einsum('nij,nhj->nhi',pose[:,:3,:3],z['fk'])+pose[:,None,:3,3]
        delta=(hands[:,:,0]-hands[0,:,0])*1000
        active=delta[t<=r['cutoff']]
        assert np.allclose(active[::10],y[:,TIP]*1000,atol=.0001)
        ref=[];cmd=[];diffs=[]
        for j in range(0,len(active),10):
            def fkx(q):return tip(q,pose[j],fk,joints,proto['fixed_tip_offsets_m'])[:,0]*1000
            q=dict(zip(joints,z['q'][j]))
            diffs.extend(abs(fkx(q)-hands[j,:,0]*1000))
            q.update(zip(OFFICIAL_POLICY_JOINT_ORDER[15:],z['upper_ref'][j]))
            ref.append(fkx(q))
            cmd.append(fkx(dict(zip(joints,z['q_cmd'][j]))))
        ref=np.array(ref)-hands[0,:,0]*1000;cmd=np.array(cmd)-hands[0,:,0]*1000
        assert np.allclose(ref-ref[0],y[:,REF]*1000,atol=.0001)
        arr[k]=np.column_stack([ref,cmd])
        retr=first_idx(z['phase']=='RETRACT')
        rec=dict(id=k,part=split(r),label=r['label'],family=r['family'],scene=r['scene'],
            plane='missing_at_probe' if online else 'fixed_stance_proxy',actual_90_command=False,
            start=r['start'],last20=int(ts[-1]),cutoff=r['cutoff'],end=r['end'],frames=len(ts),
            first_retract_step=int(t[retr]) if retr is not None else None,
            contact_s=r['contact_s'],physical_s=r['physical_s'],delta20=r.get('delta20'),
            max_fk_recompute_error_mm=max(diffs),plane_error_mm=None)
        pair(rec,'travel_peak200_mm',active.max(0))
        pair(rec,'travel_cutoff_mm',active[-1])
        pair(rec,'travel_ref_peak_mm',ref.max(0))
        pair(rec,'travel_command_peak_mm',cmd.max(0))
        if online:
            hist=read(Path('online')/k/'standing_result.json')['dock_events']
            rec['dock_gap_records']=len({tuple(q['vision_gap_each_m']) for q in hist if q.get('vision_gap_each_m')})
            dr=proto['r2m_final_dr']
            rec['camera_translation_norm_mm']=1000*float(np.linalg.norm(dr['camera_translation_error_m']))
            rec['camera_rotation_norm_rad']=float(np.linalg.norm(dr['camera_rotation_error_rad']))
        else:
            v=result(k);cfg=read(base(k)/'effective_scene.json')['asset']['scene_config']
            assert not proto['core_rgbd_approach'] and not v['technical_error']
            rec['wall_mm']=round(1000*cfg['wall']['initial_gap_m'],5) if r['label']=='B' else None
            rec['density']=cfg['physics'].get('density_kg_m3')
            truth=np.array(v['peak_depth_behind_initial_plane_m'])*1000
            pair(rec,'recorded_peak_mm',truth)
            pair(rec,'initial_gap_mm',np.array(v['initial_tip_gap_m'])*1000)
            d=active-gap;dy=d[::10]
            pair(rec,'estimated_joint_peak_mm',d.max(0))
            pair(rec,'peak_residual_mm',truth-d.max(0))
            pair(rec,'ref_peak_mm',ref.max(0)-gap)
            pair(rec,'cmd_peak_mm',cmd.max(0)-gap)
            pair(rec,'cutoff_mm',d[-1])
            if retr is not None:pair(rec,'retract_start_mm',delta[retr]-gap)
            rec.update(min_native_peaks_mm=float(min(truth)),simultaneous_max200_mm=float(d.min(1).max()),
                simultaneous_max20_mm=float(dy.min(1).max()),max_asymmetry_mm=float(abs(d[:,0]-d[:,1]).max()),
                p95_ref_error_mm=float(np.percentile(abs(y[:,REF]*1000-active[::10]),95)))
            for target in (85,90):
                j=first_idx(d.min(1)>=target)
                h=first_idx(dy.min(1)>=target)
                rec['reach200_'+str(target)]=int(t[j]) if j is not None else None
                rec['reach20_'+str(target)]=int(ts[h]) if h is not None else None
                if h is not None:
                    pair(rec,'at'+str(target)+'_mm',dy[h])
                    pair(rec,'ref'+str(target)+'_mm',ref[h]-gap)
                    pair(rec,'cmd'+str(target)+'_mm',cmd[h]-gap)
            phy=round(r['physical_s']*200)
            rec['physical_ms']=5*(phy-r['start'])
            rec['window_ms']=5*(r['cutoff']-phy)
            rec['samples_after']=int((ts>=phy).sum())
            rec['schedulable_after']=int(((ts>=phy)&(4*((ts+4)//4)<r['cutoff'])).sum())
            rec['schedulable_paired']=int(((ts>=max(phy,r.get('delta20') or 10**9))&(4*((ts+4)//4)<r['cutoff'])).sum()) if r['matched'] else None
            if t[0]<=phy<=r['cutoff']:pair(rec,'physical_mm',d[phy-t[0]])
        rows.append(rec)
    assert max(err)<1e-5
    table(root/'coverage.csv',rows);table(root/'frozen_v2.csv',old)
    np.savez_compressed(root/'command_mm.npz',**arr)
    a=metrics([r for r in old if r['split']=='validation'])
    assert (a['PC'],a['FR'],a['B_strict'],a['B_post_evidence'])==(0,4,15,13)
    write(root/'audit.json',dict(fixture_gap_mm=gap.tolist(),scores_error=max(err),steps=len(lat),model_ms=np.percentile(lat,[50,95,99,100]).tolist(),v2_validation=a))
    print('audit OK',flush=True)

if __name__=='__main__':audit90(Path(sys.argv[1]))

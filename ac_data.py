"""Verify the full exports. Rebuild every legal tick, compare frozen decisions, keep non-input data separate."""
from win_models import *
from mm_native import contract,ArmKinematics,CausalFeatureStream
from mm_policy import Binary
from ac_native import tip
from win_replay import measure
import zipfile,io
from collections import Counter
OUT=ROOT/'action'
def verify(root,folder):
    folder.mkdir(parents=True,exist_ok=True)
    cfg=contract()
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    net,cp=load('R2M20',cfg['candidate'])
    meta=[];arrays={};timing=[]
    for e in read(root/'index.json')['episodes']:
        file=root/e['file'];k=e['id']
        assert e['split']=='DEVELOPMENT_ONLY' and sha(file)==e['sha256']
        with zipfile.ZipFile(file) as z:
            def js(name,h=None):
                buf=z.read(name+'.json')
                if h:assert hashlib.sha256(buf).hexdigest()==h
                return json.loads(buf)
            inc='offline/verified.json' in z.namelist()
            prefix='offline/' if inc else ''
            r=js(prefix+'audit',e['audit_sha256']);c=js('offline/mm90' if inc else 'decisions');ex=js(prefix+'execution')
            phase=e.get('phase',0)
            obs=np.load(io.BytesIO(z.read('observed.npz'))) if 'observed.npz' in z.namelist() else {}
            observed={k:obs[k] for k in obs if k in cfg['legal_200']}
            assert c['model']==sha(cfg['candidate']) and r['label']==e['label']
            if r['label']=='P':assert js('offline/witness/audit' if inc else 'witness',r['witness'])['passage_proven']
            else:assert r['seal']['sealed']
            auth=js('authority') if 'authority.json' in z.namelist() else {}
            idx=js('legal/index',e['legal_sha256'])
            assert idx['joint_names']==cfg['joint_names']
            buf=z.read('features.npz')
            assert hashlib.sha256(buf).hexdigest()==c['stream_sha256']
            a=np.load(io.BytesIO(buf))
            x,ts,depth=a['features'],a['steps'],a['depth']
            assert np.array_equal(ts,depth[phase::10,0]) and x.shape==(len(ts),241)
            assert ts[0]==r['start']+phase and depth[-1,0]<=r['cutoff']
            encoder=CausalFeatureStream(cp['feature_names'],cp['feature_groups'],idx['joint_names'],fk,cfg,1 if phase else 10)
            plane=c['plane'];n=np.array(plane['normal'])
            assert plane['exposure_step']<=ts[0] and not plane['frontal']['truth_used']
            pos=[];re=[];command=[];arm=[];ref=[];qctrl=[];step=[]
            for part in idx['chunks']:
                buf=z.read('legal/'+Path(part['path']).name)
                assert hashlib.sha256(buf).hexdigest()==part['sha256']
                with np.load(io.BytesIO(buf)) as raw:
                    step.extend(raw['step'])
                    use=np.flatnonzero((raw['step']>=r['start'])&(raw['step']<=depth[-1,0]))
                    if not len(use):continue
                    vals={q:raw[q] for q in cfg['legal_200']}
                for i in use:
                    row={q:v[i] for q,v in vals.items()}
                    row.update({q:v[len(pos)] for q,v in observed.items()})
                    assert row['valid'] and row['phase']=='ADVANCE'
                    p=row['own_pose'];R=p[:3,:3]
                    w=row['fk']@R.T+p[:3,3];pos.append(w)
                    vec=encoder.observe(row)
                    if vec is None or (len(pos)-1)%10!=phase:continue
                    vec[[[148,151,154],[158,161,164]]]=(w-pos[max(0,len(pos)-5)])/.020
                    re.append(vec)
                    v=tip(fk,cfg,row['q'],row['upper_ref'])
                    cmd=tip(fk,cfg,row['q_cmd'],())
                    command.append(((cmd@R.T+p[:3,3]-plane['point'])@n)*1000)
                    ref.append(((v@R.T+p[:3,3]-plane['point'])@n)*1000)
                    arm.append(np.zeros(2) if not qctrl else ((v-tip(fk,cfg,row['q'],qctrl[-1]))@R.T@n)*20000)
                    qctrl.append(row['upper_ref'])
            assert np.all(np.diff(step)==1)
            err=float(abs(np.array(re)-x).max())
            de=float(abs((np.array(pos)-plane['point'])@n*1000-depth[:,1:]).max())
            s,lat,bd=measure(net,'R2M20',torch.tensor(x,dtype=torch.float32))
            se=float(np.max(np.abs(np.array(s)-[q['score'] for q in c['rows']])))
            recorded=float(np.max(abs(depth[phase::10,1:]-np.array([q['depth_mm'] for q in c['rows']]))))
            assert max(err,se)<1e-5 and recorded<.001,(k,err,de,se,recorded)
            b=Binary(cfg['decision'])
            for t,score,xx,dd in zip(ts,s,x,depth[phase::10,1:]):
                if b.tick(int(t),score,xx,dd,n):break
            request=auth.get('request') or {};resolution=auth.get('resolution') or {};applied=auth.get('applied') or {}
            first=c['diagnostic_first'] or {}
            arrays[k+'__x']=x;arrays[k+'__depth']=depth
            arrays[k+'__signals']=np.column_stack((ts,s,ref,command,arm))
            v=dict(id=k,source=e['method'],family=r['family'],physical_id=r['physical_id'],material=r['material'],gap=r['gap_mm'],
                label=r['label'],start=r['start'],cutoff=r['cutoff'],evidence=r['evidence'],guard=r['guard_step'],normal=n.tolist(),
                g_arrival=r['g_arrival'],nominal=r['nominal'],estimated_peak=ex['estimated_joint_peak_mm'],physical_peak=ex['actual_joint_peak_mm'],
                estimated85=ex['estimated_joint_peak_mm']>=85,physical85=ex['actual_joint_peak_mm']>=85,
                actual=r['G'] if e['method']=='G' else r.get('actual'),actual_active=r['active_blocked'],
                request=request.get('label'),request_step=request.get('step'),resolution=resolution.get('status'),write_step=applied.get('write_step'),
                mechanical_stop=r['mechanical_stop'],retract=r['retract'],frames=len(ts),sha256=e['sha256'],raw=len(step),
                err=err,score_err=se,tip_plane_difference=de,depth_err=recorded,first_C=first.get('step'),replayed_C=(b.first or {}).get('step'),outcome=first.get('label'),
                phase=phase,measured=bool(observed),true_at85=js('offline/verified').get('true_at_85_mm') if inc else None,
                first_score=next((s[i] for i,t in enumerate(ts) if t==first.get('step')),None))
            meta.append(v)
            print(k,err,de,se,v['actual'],v['first_C'],v['replayed_C'],flush=True)
    table(folder/'audit.csv',meta);write(folder/'index.json',meta)
    np.savez_compressed(folder/'verified.npz',**arrays)
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))

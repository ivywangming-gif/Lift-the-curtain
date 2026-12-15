"""Per-frame CPU replays, immutable data and first-order comparisons. No control code."""
from win_models import *
from sim5090_falcon_foundation import ArmKinematics
from collections import defaultdict
from statistics import median

def chunks(folder):
    parts=[]
    for c in read(folder/'index.json')['chunks']:
        f=folder/Path(c['path'].replace('\\','/')).name
        assert sha(f)==c['sha256']
        with np.load(f) as z:
            active=np.isin(z['phase'],['ADVANCE','HOLD'])
            if active.any():parts.append({k:z[k][active] for k in ['step','own_pose','fk','qdot','q_cmd','effort']})
    x={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    assert (np.diff(x['step'])==1).all()
    pose=x.pop('own_pose')
    pos=np.einsum('nij,nhj->nhi',pose[:,:3,:3],x.pop('fk'))+pose[:,None,:3,3]
    x['v']=np.diff(pos,axis=0,prepend=pos[:1])[:,:,0]/.005
    return x

def first(t,mask):
    i=np.flatnonzero(mask)
    return int(t[i[0]]) if len(i) else None

def prepare(m,cp):
    inputs={20:{},50:{}};info={};raw={}
    joints=cp['feature_names'];fk=ArmKinematics(ROOT/'source/g1.urdf')
    for r in m['attempts']:
        k=r['id'];folder=Path(r['raw'])
        raw[k]=chunks(folder/'200hz')
        tx=raw[k]['step'];cut=int(r['history']['cutoff_step'])
        assert tx[-1]<=cut and abs(r['end_s']-cut*.005)<1e-6
        inter=r['interaction']
        info[k]=dict(id=k,split=r['split'],family=r['family'],scene=r['scene'],label=r['reference'],
            cutoff=cut,end=r['controller_end'],contact_s=min(i for i in inter['first_near'] if i),
            physical_s=inter.get('first_2mm_s') if r['reference']=='B' else inter.get('first_10mm_s'),
            matched=None,actual_step=None,applied_step=None,actual=None)
        for hz,f in [(20,folder/'20hz.npz'),(50,D/'clock50/histories_50hz'/(k+'.npz'))]:
            with np.load(f) as a:
                if 'feature_names' in a:assert a['feature_names'].tolist()==joints
                steps=np.rint(a['timestamps']*200).astype(int)
                inputs[hz][k]=torch.from_numpy(a['observations'])
                assert np.array_equal(steps,tx[::200//hz])
    for v in read('online/summary.json'):
        k=v['scene']
        if k=='S0':continue
        folder=D/'online'/k/'200hz'
        raw[k]=chunks(folder)
        case=Path('online')/k
        seq=api.rebuild(folder,read(case/'protocol.json'),cp,fk,v['cutoff'],(10,4))
        for hz in [20,50]:
            ticks=seq[200//hz]
            assert np.array_equal([s for s,_,_ in ticks],raw[k]['step'][::200//hz])
            inputs[hz][k]=torch.from_numpy(np.stack([x for _,_,x in ticks]))
        e=read(case/'pointgoal_r2m.json')
        a=e['applied'] or {};d=e['first_threshold'] or {}
        assert a=={} or a['command_step']==v['cutoff']==4*((a['step']+3)//4)
        info[k]=dict(id=k,split='online',family='online_'+k,scene=k,label='B' if k in ('S3','S4','S5','S6') else 'P',
            cutoff=v['cutoff'],end=v['retract_reason'],contact_s=None,physical_s=None,matched=None,
            actual_step=d.get('step'),applied_step=a.get('command_step'),actual=a.get('decision','UNDECIDED'))
    for k,r in info.items():
        x=raw[k];t=x['step'];r.update(start=int(t[0]),last200=int(t[-1]))
        assert t[-1]<=r['cutoff'] and not r['cutoff']%4
        # Standalone response proxy. Compare current tip velocity against a 50 ms prior,
        # with minimum prior speed; not a physical label or a model input.
        v=x['v']
        mask=np.any((v[:-10]>.03)&(v[10:]<.012),axis=1)
        r['decel200']=first(t[10:],mask)
        for hz in (20,50):
            stride=200//hz
            r['decel'+str(hz)]=first(t[::stride],np.r_[np.zeros(10,bool),mask][::stride])
        ctrl=k.split('_')[0]+('_S2' if r['scene']=='H5' else '_S1')
        if r['label']!='B' or ctrl not in info:continue
        y=raw[ctrl];n=min(len(t),len(y['step']))
        assert info[ctrl]['family']==r['family'] and np.array_equal(t[:n],y['step'][:n])
        def outer(i):
            s=read(D/'episodes'/i/'effective_scene.json')['asset']['scene_config']
            return [s[q] for q in ('physics','geometry','topology','sheets')]
        if outer(k)!=outer(ctrl):continue
        r['matched']=ctrl
        dv=abs(x['v'][:n]-y['v'][:n]).max(1)
        dq=abs(x['qdot'][:n]-y['qdot'][:n]).max(1)
        mask=(dv>=.01)|(dq>=.10)
        for hz in (200,50,20):
            stride=200//hz
            r['delta'+str(hz)]=first(t[:n:stride],mask[::stride])
            r['slots'+str(hz)]=int(mask[::stride].sum())
    return inputs,info

@torch.inference_mode()
def measure(model,key,x):
    state=None;probs=[];lat=[]
    for frame in x:
        xx=frame.reshape(1,1,-1)
        start=time.perf_counter_ns()
        if key=='MLP20':o=model(xx,torch.ones(1,dtype=torch.long))
        else:o,state=model.step(xx,state)
        probs.append(float(o['p_trav'][0,-1]))
        lat.append((time.perf_counter_ns()-start)/1e6)
    batch=model(x[None],torch.tensor([len(x)]))['p_trav'][0].numpy()
    diff=float(np.max(abs(batch-probs)))
    if diff>3e-5:raise ValueError((key,diff))
    return probs,lat,diff

def fixed(x,names):
    from fixed_e2 import CoreRules
    e=CoreRules(names,kind='E2',window=.3);votes=[]
    for i,v in enumerate(x):
        r=e.observe(i*.05,v.numpy(),'ADVANCE')
        votes.append(0 if r['action']=='HOLD' else 1 if any(q['admissible_at_full_budget'] for q in r['votes'].values()) else .5)
    return votes

def run(out):
    m=audit(); _,base=load('R2M20',existing['R2M20'])
    x,info=prepare(m,base)
    out.mkdir(exist_ok=False,parents=True)
    write(out/'times.json',info)
    cert=[]
    for k,v in V1['evidence'].items():
        if k not in V1['decisions']:continue
        a=V1['decisions'][k]
        cert.append(dict(id=k,label=v['label'],frames=v['frames'],cutoff=v['cutoff_step'],**a))
    table(out/'calibration_v1.csv',cert)
    ref=defaultdict(list)
    for r in csvread('early20/timeline.csv'):
        for method,col in [('R2M20','r2m_p_trav'),('NoMemory20','gru_p_trav')]:
            ref[method,r['episode_id']].append(float(r[col]))
    for r in csvread('clock50/score_trajectories.csv'):
        ref['R2M50' if r['method']=='R2-M' else 'NoMemory50',r['episode_id']].append(float(r['p_trav']))
    for k in info:
        if info[k]['split']=='online':
            ref['R2M20',k]=[q['score_P'] for q in read('online/'+k+'/pointgoal_r2m.json')['rows']]
    record={}
    for key,path in {**existing,**{k:out.parent/'models'/(k+'.pt') for k in new},'E220':None}.items():
        hz=int(key[-2:]);scores={};cost=[];err=[];parity=[]
        if path:
            net,c=load(key,path)
            assert c['feature_names']==base['feature_names'] and c['feature_groups']==base['feature_groups']
        for k,sequence in x[hz].items():
            if path:
                p,lat,diff=measure(net,key,sequence);parity.append(diff);cost+=lat
            else:
                begin=time.perf_counter()
                p=fixed(sequence,base['feature_names'])
                cost.append((time.perf_counter()-begin)*1000/len(p))
            scores[k]=p
            if (key,k) in ref:err.append(float(max(abs(np.array(p)-ref[key,k]))))
        if key in existing:assert len(err)>=145 and max(err)<3e-5,(key,max(err))
        write(out/(key+'.json'),scores)
        record[key]=dict(file=str(path),sha256=sha(path) if path else None,params=sum(t.numel() for t in net.parameters()) if path else 0,
             p50_ms=float(np.median(cost)),p95_ms=float(np.percentile(cost,95)),reference_error=max(err,default=None),stream_batch=max(parity,default=None))
        print(key,record[key],flush=True)
        write(out/'identity.json',record)
if __name__=='__main__':run(Path(sys.argv[1]))

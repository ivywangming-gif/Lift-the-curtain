"""Paired perturbations of measured streams, never additional independent episodes."""
from mm_eval import *
def contaminate(k,x,kind,seed,fk,dd=1):
    rng=np.random.default_rng(seed)
    y=x.copy()
    if kind=='state':
        # One percent translation scale and one milliradian gravity projection bias.
        y[:,[147,157,148,158,145,155,167]]*=1.01
        y[:,166]+=.001
    elif kind=='load':
        y[:,87:116]+=rng.normal(0,.05,size=y[:,87:116].shape)
    else:
        joints,z=raw(k)
        proto=read(D/'episodes'/k/'protocol.json')
        offset=proto['fixed_tip_offsets_m']
        noise=np.broadcast_to(rng.uniform(-.0005,.0005,29),z['q'].shape) if kind=='bias' else rng.normal(0,.0001,z['q'].shape)
        anchor=None
        for i in range(len(y)):
            j=10*i
            def diff(j):
                p=z['own_pose'][j]
                world=tip(dict(zip(joints,z['q'][j]+noise[j])),p,fk,joints,offset)
                return world-(z['fk'][j]@p[:3,:3].T+p[:3,3])
            err=diff(j)
            if anchor is None:anchor=err
            local=err@z['own_pose'][j,:3,:3]
            vel=(err-diff(j-dd))/(.005*dd) if j else err*0
            y[i,:29]+=noise[j];y[i,116:145]-=noise[j]
            for hand,b in enumerate([146,156]):
                y[i,b:b+9]=x[i,b:b+9]+np.stack((local[hand],err[hand]-anchor[hand],vel[hand]),axis=1).reshape(-1)
            if kind=='noise':y[i,29:58]+=rng.normal(0,.005,29)
    return y

@torch.inference_mode()
def predict(net,data):
    stack=[torch.from_numpy(v) for v in data.values()]
    x=torch.nn.utils.rnn.pad_sequence(stack,batch_first=True)
    lengths=torch.tensor(list(map(len,stack)))
    y=net(x,lengths)['p_trav'].numpy()
    return {k:y[i,:len(v)].tolist() for i,(k,v) in enumerate(data.items())}

def stress(out,streams_all=None,scores=None,dd=1):
    rule=read(out/'locked.json')
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    nets=[load('R2M20',f)[0] for f in (existing['R2M20'],out/'tuned.pt')]
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    valid={k:v for k,v in (streams_all or streams(out)).items() if TIMES[k]['split']=='validation'}
    results=[];cases=[]
    def case(tag,data,p=None,seed=0,**kw):
        if p is None:p=[predict(net,data) for net in nets]
        for model in 'ABC':
            rows=[replay(k,a,p[int(model=='C')][k],model,gap,rule=RULE if model=='A' else rule,**kw) for k,a in data.items()]
            cases.extend(dict(condition=tag,seed=seed,**r) for r in rows)
            results.append(dict(condition=tag,seed=seed,method=model,**stats(rows)))
    p0=scores or [read('study/streams/R2M20.json'),read(out/'tuned_scores.json')]
    case('nominal',valid,p0)
    for t in (-30,-10,-5,5,10,30):case('plane%+d'%t,valid,p0,depth_bias=np.array([t,t]))
    for side in (0,1):
        b=np.zeros(2);b[side]=-10
        case('hand%d_minus10'%side,valid,p0,depth_bias=b)
    for c,e in [(5,5),(5,20),(5,40),(10,0),(10,20)]:
        case('compute%d_effect%d'%(c,e),valid,p0,compute=c,effect=e)
    for kind in ('state','bias','load','noise'):
        for seed in ([50900] if kind=='state' else [50900,50901,50902]):
            a={k:contaminate(k,v,kind,seed+i*121,fk,dd) for i,(k,v) in enumerate(valid.items())}
            case(kind,a,seed=seed)
    table(out/'stress.csv',results);table(out/'perturbed_episodes.csv',cases)
    for r in results:
        if r['method']!='A':print(*(r[k] for k in ['method','condition','PP','active_FR','BP','strict_B','post_B']))
if __name__=='__main__':stress(Path(sys.argv[1]))

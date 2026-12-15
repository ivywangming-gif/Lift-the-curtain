"""Single causal sensitivity check. All 20 Hz ticks stay in their original positions."""
from mm_stress import *
def diff_window(k,x,seed,fk,dd,amp):
    joints,z=raw(k);offset=read((Path('online')/k if TIMES[k]['split']=='online' else D/'episodes'/k)/'protocol.json')['fixed_tip_offsets_m']
    rng=np.random.default_rng(seed);eps=rng.normal(0,amp,z['q'].shape)
    y=x.copy()
    def pos(j):
        p=z['own_pose'][j]
        return tip(dict(zip(joints,z['q'][j]+eps[j])),p,fk,joints,offset)
    for i in range(len(x)):
        j=i*10;now=pos(j)
        if i==0:start=now
        if amp:
            y[i,:29]+=eps[j];y[i,116:145]-=eps[j]
            y[i,29:58]+=rng.normal(0,amp*50,29)
        p=z['own_pose'][j]
        local=(now-p[:3,3])@p[:3,:3]
        vel=(now-pos(j-dd))/(.005*dd) if i else np.zeros_like(now)
        for h,b in enumerate([146,156]):
            y[i,b:b+9]=np.stack([local[h],now[h]-start[h],vel[h]],1).flatten()
    return y
def run(out):
    rule=read(out/'locked.json');gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    net=load('R2M20',out/'tuned.pt')[0];fk=ArmKinematics(ROOT/'source/g1.urdf')
    valid={k:x for k,x in streams(out).items() if TIMES[k]['split']!='train'}
    summary=[];all_rows=[]
    for dd in (1,4):
        for amp in (0.,.00001,.0001):
            for seed in ([50900] if not amp else [50900,50901,50902]):
                a={k:diff_window(k,x,seed+i*121,fk,dd,amp) for i,(k,x) in enumerate(valid.items())}
                p=predict(net,a)
                rows=[replay(k,x,p[k],'C',gap,rule=rule) for k,x in a.items()]
                h=stats([r for r in rows if r['split']=='validation'])
                on=[r for r in rows if r['split']=='online']
                info=dict(window_ms=dd*5,sigma=amp,seed=seed)
                all_rows.extend(dict(**info,**r) for r in rows)
                s=dict(**info,**h,online_strict=sum(r['strict'] for r in on),online_FR=sum(r['label']=='P' and r['active'] for r in on))
                summary.append(s)
                print(*(s[k] for k in ('window_ms','sigma','seed','PP','strict_B','post_B','online_strict','online_FR')),flush=True)
    table(out/'noise_window.csv',summary);table(out/'noise_window_rows.csv',all_rows)
if __name__=='__main__':run(Path(sys.argv[1]))

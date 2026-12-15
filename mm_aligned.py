"""Locked 20 ms backward difference at the original 20 Hz clock, all comparators."""
import shutil
from mm_eval import *
import mm_charts,mm_stress

VI=[[148,151,154],[158,161,164]]
def aligned(out):
    data=streams(out)
    for k,x in data.items():
        _,z=raw(k)
        p=z['own_pose']
        w=np.einsum('nij,nhj->nhi',p[:,:3,:3],z['fk'])+p[:,None,:3,3]
        j=np.arange(1,len(x))*10
        x[1:,VI]=(w[j]-w[j-4])/.020
        assert (x[0,VI]==0).all()
    return data

def run(root):
    folder=root/'aligned'
    folder.mkdir(exist_ok=True)
    for name in ['audit.json','locked.json','calibration.json','tuned.pt']:
        shutil.copyfile(root/name,folder/name)
    x=aligned(root)
    scores=[]
    for name,f in [('old',existing['R2M20']),('tuned',root/'tuned.pt')]:
        net,_=load('R2M20',f)
        p={};lat=[];err=[]
        for k,a in x.items():
            p[k],ms,d=measure(net,'R2M20',torch.from_numpy(a))
            err.append(d);lat+=ms
        scores.append(p)
        write(folder/(name+'_scores.json'),p)
        write(folder/(name+'_runtime.json'),dict(ms=np.percentile(lat,[50,95,99,100]).tolist(),max_diff=max(err)))
    rows=[];on=[]
    gap=np.array(read(root/'audit.json')['fixture_gap_mm'])
    rule=read(root/'locked.json')
    with np.load(root/'command_mm.npz') as c:
        for m in 'ABC':
            for k,y in x.items():
                r=replay(k,y,scores[int(m=='C')][k],m,gap,c[k],RULE if m=='A' else rule)
                (on if TIMES[k]['split']=='online' else rows).append(r)
    table(folder/'episodes.csv',rows);table(folder/'online_shadow.csv',on)
    for key in ('split','part','scene','family'):
        table(folder/(key+'.csv'),groups(rows,['method','split']+([] if key=='split' else [key])))
    for r in groups(rows,['method','split']):
        print(*(r[k] for k in ('method','split','PP','PB','BB','active_FR','active_B','strict_B','post_B','paired','post_margin_ms','mean_margin_all_B')),flush=True)
    for r in on:
        if r['label']=='B' or r['active']:print(r['method'],r['id'],r['reason'],r['decision_ms'],r['margin_ms'])
    mm_charts.run(folder,x,scores)
    mm_stress.stress(folder,x,scores,4)

if __name__=='__main__':run(Path(sys.argv[1]))

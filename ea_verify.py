"""Read-only release tests. Run after r2m_cpu.py unpack."""
from pathlib import Path
import hashlib
from ea_observer import Observer, Gate
from win_models import ROOT,read,csvread,sha,np,torch,existing,load
from collections import Counter

def verify(folder=ROOT/'evidence'):
    for line in (ROOT/'EA_SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert sha(ROOT/name)==h,name
    obs=Observer(folder)
    rows=csvread(folder/'episodes.csv')
    assert len(rows)==12*154
    summary=csvread(folder/'summary.csv')
    for r in summary:
        a=[v for v in rows if all(r[k]==v[k] for k in ('split','model','rule'))]
        assert len(a)==len(set(v['id'] for v in a))==int(r['N'])
        c=Counter((v['label'],v['first']) for v in a)
        assert [c[x,y] for x,y in ('PP','BB','PB','BP')]==[int(r[k]) for k in ('PC','BC','FR','FP')]
        assert sum(v['first']=='U' for v in a)==int(r['U'])
        assert sum(v['label']=='B' and v['executable']=='B' for v in a)==int(r['B_strict'])
        if r['split']=='validation' and r['model']=='old' and r['rule']=='V2':
            assert [int(r[q]) for q in ('PC','FR','U','B_strict','B_post_evidence')]==[0,4,4,15,13]
    for model in ('fresh','warm'):
        path=folder/(model+'.pt')
        assert sha(path)==read(folder/(model+'_id.json'))['sha256']
        net,cp=load('R2M20',path)
        assert cp['feature_names']==obs.names and len(net.state_dict())==len(obs.net.state_dict())
    # Ensure that the same initial trajectory yields the same commit independent
    # of replay length, file name or later controller action.
    for k in ('d_S2','la_S2','la_H5','r05a_S2','d_S6'):
        expected=next(r for r in rows if r['rule']=='EA3' and r['id']==k)
        with np.load(ROOT/'data'/'episodes'/k/'20hz.npz') as z:
            assert z['feature_names'].tolist()==obs.names
            obs=Observer(folder)
            for t,x in zip(z['timestamps'],z['observations']):
                first=obs.tick(round(float(t)*200),x)['first']
                if first:break
            assert (first or {}).get('decision','U')[0]==expected['first']
            assert (first or {}).get('step',0)==int(expected['decision_step'] or 0)
    # With no physical progress, even a constantly high score must not release.
    x=np.zeros(241,dtype=np.float32)
    x[obs.names.index('v5_phase/ADVANCE')]=x[obs.names.index('observation/valid')]=1
    gate=Gate(obs.names,obs.gate.r)
    for i in range(110):assert gate.tick(i*10,.999,x) is None
    print('OK: package, policy, checkpoints, 1848 first-decision rows, historical baseline and stream tests')

if __name__=='__main__':verify()

"""Reproduce the handed-off protocol without importing Native. Run with python -I."""
import os,sys,json,csv,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
import r2m_cpu as api
import numpy as np
import torch
import v3_train as tr
from sim5090_expa_v2_models import CoreV4Memory,BinarySequenceControl
from sim5090_expa_r5_models import FullBudgetTCN
from v3_pointgoal_policy import Decision
from v3_pointgoal_drop import DropDecision
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
D=ROOT/'data'
read=lambda f:json.loads(Path(f).read_text(encoding='utf-8-sig'))
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def write(f,v):Path(f).write_bytes((json.dumps(v,indent=2,allow_nan=False)+'\n').encode())
def table(f,rows):
    with Path(f).open('w',encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def csvread(f):
    with Path(f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
V1=read('registry/POINTGOAL_A2_CALIBRATED_POLICY_V1.json')
V2=read('registry/POINTGOAL_A2_CALIBRATION_V2_RULE_ONLY.json')
existing={'R2M20':'training/r2m_dev.pt','NoMemory20':'early20/gru/gru_dev.pt',
          'R2M50':'clock50/R2_M/checkpoint.pt','NoMemory50':'clock50/R1_GRU/checkpoint.pt'}
new=['MLP20','GRU20','TCN20','NoAction20']
def audit():
    sums={}
    for line in Path('SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert sha(f)==h,f
        sums[f]=h
    assert V1['checkpoint_sha256']==V2['checkpoint_sha256']==sha(existing['R2M20'])
    assert V2['base_code_sha256']==V1['policy_code_sha256']==sha('source/v3_pointgoal_policy.py')
    assert V2['drop_code_sha256']==sha('source/v3_pointgoal_drop.py')
    m=api.manifest(D)
    assert m['source_sha256']==V2['canonical_sha256']
    a,b=[set(r['family'] for r in m['attempts'] if r['split']==s) for s in ['train','validation']]
    assert not a&b and (len(a),len(b))==(24,6)
    print('Verified',len(sums),'files; 24/6 families',flush=True)
    return m
def construct(k,n,g,mu,sd):
    if k=='TCN20':return FullBudgetTCN(n,g,mu,sd)
    if k=='MLP20':return BinarySequenceControl('MLP-S',n,g,mu,sd)
    return CoreV4Memory(n,g,mu,sd,memory=k.startswith(('R2M','NoAction')),prediction=False,
        input_mode={'GRU20':'concat','NoAction20':'no_action'}.get(k,'shared'),sample_dt=1/int(k[-2:]))
def load(k,f):
    c=torch.load(f,map_location='cpu',weights_only=True)
    assert c.get('sample_dt',.05)==1/int(k[-2:])
    net=construct(k,c['feature_names'],c['feature_groups'],c['mean'],c['std'])
    net.load_state_dict(c['model'],strict=True)
    return net.eval(),c
def train(out):
    m=audit()
    data,t,pairs,(names,groups)=tr.matched(m['attempts'])
    tb,vb=[list(tr.batches(data,pairs,s)) for s in ('train','validation')]
    mu,sd=tr.normalization([xx for x,_,_ in tb for xx in x],names,groups)
    _,cp=load('R2M20',existing['R2M20'])
    assert torch.equal(mu,cp['mean']) and torch.equal(sd,cp['std'])
    assert cp['manifest_sha256']==m['source_sha256'] and len(pairs)==205
    out.mkdir(parents=True,exist_ok=False)
    for key in new:
        torch.manual_seed(tr.SEED)
        net=construct(key,names,groups,mu,sd)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        start=time.perf_counter();curve=[]
        for epoch in range(31):
            if epoch:
                net.train();opt.zero_grad(set_to_none=True)
                loss=tr.evaluate(net,tb);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            with torch.inference_mode():
                curve.append(dict(epoch=epoch,train=float(tr.evaluate(net,tb)),validation=float(tr.evaluate(net,vb))))
        torch.save(dict(model=net.state_dict(),method=key,feature_names=names,feature_groups=groups,
             mean=mu,std=sd,seed=tr.SEED,epochs=30,sample_dt=.05,scope='DEV_ONLY',manifest_sha256=m['source_sha256']),out/(key+'.pt'))
        table(out/(key+'.csv'),curve)
        print(key,curve[-1],time.perf_counter()-start,flush=True)
if __name__=='__main__':train(Path(sys.argv[1]))

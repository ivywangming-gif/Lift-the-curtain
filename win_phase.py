"""Online-diagnostic only. Vary the sampler, never the history or model."""
from win_decisions import *
from sim5090_falcon_foundation import ArmKinematics
from win_replay import measure

def run(root):
    folder=root/'streams'
    info=read(folder/'times.json')
    nets={key:load(key,existing[key]) for key in ['R2M20','R2M50']}
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    out=[];ticks=[];cost=[]
    for k,r in info.items():
        if r['split']!='online':continue
        raw=api.rebuild(D/'online'/k/'200hz',read('online/'+k+'/protocol.json'),nets['R2M20'][1],fk,r['cutoff'],(1,))[1]
        e=read('online/'+k+'/pointgoal_r2m.json')
        for row in e['rows']:cost.append(dict(id=k,**row,total_ms=row['encode_ms']+row['inference_ms']))
        for key,(net,cp) in nets.items():
            hz=int(key[-2:]);stride=200//hz
            for phase in range(stride):
                frames=raw[phase::stride]
                steps=[f[0] for f in frames]
                x=torch.from_numpy(np.stack([f[2] for f in frames]))
                p,_,_=measure(net,key,x)
                if phase==0:
                    assert np.max(abs(np.array(p)-read(folder/(key+'.json'))[k]))<2e-6
                for rule,spec in rules(hz).items():
                    c=decide(spec,steps,p,True)
                    a=apply(r,c)
                    if phase==0 and rule=='V2':
                        for i,(t,y) in enumerate(zip(steps,p)):
                            lag=spec['lag_frames']
                            eligible=i>=hz and p[i-lag]>.97 and p[i-lag]-y>.08
                            ticks.append(dict(id=k,model=key,step=t,score=y,qualified_drop=int(eligible),
                                left_v=float(x[i,cp['feature_names'].index('left/velocity/x')]),
                                right_v=float(x[i,cp['feature_names'].index('right/velocity/x')])))
                    out.append(dict(id=k,model=key,rule=rule,label=r['label'],phase_ms=phase*5,
                                     frames=len(p),cutoff=r['cutoff'],**a))
    table(root/'phase.csv',out)
    table(root/'online_ticks.csv',ticks)
    table(root/'measured_latency.csv',cost)
    for key in nets:
        for k in sorted({r['id'] for r in out}):
            a=[r for r in out if (r['model'],r['rule'],r['id'])==(key,'V2',k)]
            print(key,k,len(a),sum(r['first']=='B' for r in a),sum(r['executable']=='B' for r in a),sum(r['first']=='P' for r in a),sum(r['first']=='B' and r['margin_ms']>20 for r in a))
if __name__=='__main__':run(Path(sys.argv[1]))

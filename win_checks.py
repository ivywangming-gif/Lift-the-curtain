"""Run after generating the study. Validate clocks and first-decision integrity."""
from win_decisions import *
from win_observer import Observer
from sim5090_falcon_foundation import ArmKinematics

def checks(root):
    m=audit()
    d=root/'final';streams=root/'streams'
    rows=csvread(d/'episodes.csv')
    assert len(rows)==154*37
    assert len({(r['id'],r['model'],r['rule']) for r in rows})==len(rows)
    assert all(int(r['last_step'])<=int(r['cutoff']) for r in rows)
    assert not any(r['decision_step'] and int(r['decision_step'])>int(r['last_step']) for r in rows)
    policies=read(d/'policies.json')
    tick=Candidate(policies['at20']['V2'])
    for i,y in enumerate([.99]*20+[.90]+[.99]*100):
        c=tick.tick(i*10+1,y)
        if i>=20:assert c['frame']==21 and c['decision']=='BLOCKED'
    for k in ('V1','V2','V3','Persistent'):
        s=policies['at20'][k]
        assert not decide(s,range(1,941,10),[1.]*94)
        assert decide(s,range(1,951,10),[1.]*95)['frame']==95
        assert not decide(s,range(1,201,10),[0.]*20)
    assert apply(dict(start=1,end='BIMANUAL_UNLOAD',cutoff=212,physical_s=None,contact_s=None),
               dict(decision='BLOCKED',step=211))['executable']=='U'
    try:
        q=Candidate(s);q.tick(1,.9);q.tick(12,.95)
        raise AssertionError
    except ValueError:pass
    online=[]
    for v in read('online/summary.json'):
        if v['scene']=='S0':assert not v['frames'];continue
        k=v['scene']
        ev=read(f'online/{k}/standing_result.json')['dock_events']
        start=next(x['time_s'] for x in ev if x['phase']=='extend')
        end=next(x for x in ev if x['phase']=='retract' and x['previous']=='extend')
        assert round(end['time_s']*200)==v['cutoff'] and end['reason']==v['retract_reason']
        actual=read(f'online/{k}/pointgoal_r2m.json')
        assert round(start*200)+1==actual['rows'][0]['step']
        a=actual['applied'] or {}
        online.append(dict(scene=k,extend_s=start,first_input=actual['rows'][0]['step'],last_input=actual['rows'][-1]['step'],
                 actual_first=a.get('step'),actual_command=a.get('command_step'),actual_delay=a.get('delay_ms'),retract=v['cutoff'],reason=end['reason']))
    table(d/'actual_events.csv',online)
    for hz in (20,50):
        model=f'R2M{hz}';scores=read(streams/(model+'.json'))
        for k in ('S2','S4','S6'):
            folder=D/'online'/k/'200hz'
            index=read(folder/'index.json')
            ob=Observer(hz,'V3',joints=index['joint_names'],kinematics=ArmKinematics(ROOT/'source/g1.urdf'),
                        protocol=read(f'online/{k}/protocol.json'))
            out=[]
            for f in index['chunks']:
                with np.load(folder/Path(f['path']).name) as z:
                    active=np.flatnonzero(np.isin(z['phase'],['ADVANCE','HOLD']))
                    if not len(active):continue
                    data=dict(z)
                    for j in active:
                        a=ob.observe({k:v[j] for k,v in data.items() if v.ndim and len(v)==len(data['step'])})
                        if a is not None:out.append(a)
            np.testing.assert_allclose([a['score_P'] for a in out],scores[k],atol=3e-6)
            expected=next(r for r in rows if r['id']==k and r['model']==model and r['rule']=='V3')
            assert str((out[-1]['shadow_first'] or {}).get('step',''))==expected['decision_step']
            assert not any(r['authority'] for r in out)
    print('Verified 5698 records, first-hit guards, chronological replay and dual-clock observer parity')
if __name__=='__main__':checks(Path(sys.argv[1]))

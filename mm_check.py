"""Cross-check all canonical raw streams through the exact Linux entry, using a single fixture plane."""
from mm_native import Observer,contract,projection
from mm_eval import *
def observations(k):
    folder=D/'episodes'/k/'200hz'
    j=read(folder/'index.json')
    for c in j['chunks']:
        f=folder/Path(c['path']).name
        assert sha(f)==c['sha256']
        with np.load(f) as z:
            use=np.flatnonzero(z['phase']=='ADVANCE')
            if not len(use):continue
            a={q:z[q] for q in z.files}
        for i in use:yield {q:v[i] for q,v in a.items()}

def check(out):
    cfg=contract();src=out/'aligned'
    scores=read(src/'tuned_scores.json')
    x=streams(out);gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    trials=[];firsts={};aligned_errors=[];runtime=[];native=[]
    for k,r in TIMES.items():
        if r['split']=='online':continue
        row=next(observations(k))
        assert read(D/'episodes'/k/'200hz/index.json')['joint_names']==cfg['joint_names']
        assert np.allclose(read(D/'episodes'/k/'protocol.json')['fixed_tip_offsets_m'],cfg['fixed_tip_offsets_m'])
        p=row['own_pose']
        firsts[k]=(row['fk']@p[:3,:3].T+p[:3,3])[:,0]*1000
    common=float(np.median([np.mean(firsts[k]+gap) for k in firsts if split(TIMES[k])=='fit']))
    for k,v in firsts.items():
        s=Observer([common*.001,0,0],[1,0,0],15.)
        z=TIMES[k]
        if k=='la_S2':example=next(observations(k))
        for row in observations(k):
            t=int(row['step'])
            tm=time.perf_counter_ns()
            tick=s.observe(row)
            if tick is None:continue
            runtime.append((time.perf_counter_ns()-tm)/1e6)
            i=(t-z['start'])//10
            aligned_errors.append(abs(tick['score']-scores[k][i]))
            d=x[k][i,TIP]*1000+v-common
            assert np.allclose(tick['depth_mm'],d,atol=.0001)
            if tick.get('label'):break
        f=s.terminal or s.finish(z['cutoff'],'GUARD' if z['end']=='BIMANUAL_UNLOAD' else 'BUDGET')
        assert not f['authority'] and f['label'] in cfg['labels']
        native.append(dict(id=k,split=z['split'],label=z['label'],prediction=f['label'],reason=f['reason'],
            first=f['step'],first_gap_L=common-v[0],first_gap_R=common-v[1],
            last_observed_L=d[0],last_observed_R=d[1],request=f['request']))
        assert s.finish(z['cutoff'],'SAFE_END')['label']==f['label']
    assert len(native)==145 and max(aligned_errors)<1.e-5
    table(out/'common_fixture.csv',native)
    for z in ['train','validation']:
        print(z,Counter((a['label'],a['prediction'],a['reason']) for a in native if a['split']==z))
    assert np.allclose(projection([0,0,0],[.8,.6,0],np.array([[.1,.01,0],[.1,.02,0]])),[86,92])
    for invalid in ['gap','bad_bound','bad_normal','valid','protection']:
        try:
            s=Observer([.34,0,0],[1,0,0] if invalid!='bad_normal' else [0,0,0],16 if invalid=='bad_bound' else 10)
            s.observe(example)
            if invalid=='protection':
                end=s.observe(dict(example,step=example['step']+1),protection=True)
                assert end['label']=='BLOCKED' and end['request']=='NO_MODEL_COMMAND'
                continue
            if invalid=='gap':s.observe(dict(example,step=example['step']+2))
            if invalid=='valid':s.observe(dict(example,step=example['step']+1,valid=False))
        except ValueError:
            assert invalid!='protection'
            continue
        raise AssertionError(invalid)
    b=Binary(cfg['decision'])
    a=x['la_S2'][0].copy()
    assert b.tick(1,.1,a,[90,90])['label']=='BLOCKED'
    b=Binary(cfg['decision'])
    for i in range(110):assert b.tick(1+10*i,.99,a,[90.,75.]) is None
    assert b.tick(1101,.99,a,[90,90])['reason']=='BUDGET'
    info=dict(cases=len(native),common_plane_mm=common,compared_ticks=len(runtime),score_error=max(aligned_errors),
              update_ms=np.percentile(runtime,[50,95,99,100]).tolist(),over5=sum(v>5 for v in runtime),test='PASS')
    print(info)
    write(out/'stream_check.json',info)
if __name__=='__main__':check(OUT)

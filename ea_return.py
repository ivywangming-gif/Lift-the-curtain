"""One bounded fallback on the original checkpoint after saturation failure."""
from ea_eval import *

# Fit histories exhibit normal single-hand asymmetry. Use net loss of bilateral
# speed over one sample, not an absolute low speed during late compliant motion.
BACK=[dict(A,support='innovation',block_below=b,mean_decel_mps=d,pass_above=.5)
      for b in (.15,.35) for d in (.005,.010)]

def compare(out,data,n):
    rows,pset=evaluate(out,data,n)
    p=pset['old']
    def run(s,part=None):
        return [dict(model='old',rule='EA3',**replay(k,r,data[k],n,p[k],s)) for k,r in TIMES.items() if not part or split(r)==part]
    base=metrics(run('V2','rule'))
    candidates=[]
    for i,s in enumerate(BACK):
        h=metrics(run(s,'rule'))
        # Require non-regression in evidence-backed opportunities on rule families if feasible.
        loss=(h['FP'],max(0,base['B_post_evidence']-h['B_post_evidence']),h['FR'],
              -h['PC_applied_window']-h['B_strict'],-h['B_post_evidence'],-h['lead_mean_with_misses_ms'],i)
        candidates.append(dict(index=i,**s,**h,rank=loss))
    i=min(candidates,key=lambda q:q['rank'])['index']
    table(out/'fallback_grid.csv',candidates)
    write(out/'observer.json',dict(version='EA-V3.2',authority=False,rule=BACK[i],index=i,
          checkpoint='../'+existing['R2M20'],sha256=sha(existing['R2M20'])))
    rows+=run(BACK[i])
    for name,keys in [('summary',['split']),('partition',['part']),('families',['split','family']),('scenes',['split','scene'])]:
        stats=summarize(rows,['model','rule']+keys)
        table(out/(name+'.csv'),stats)
        if name=='summary':
            for s in stats[-3:]:print(s)
    table(out/'episodes.csv',rows)
    table(out/'uncertainty.csv',uncertainty(rows))
    return rows,pset

if __name__=='__main__':
    data,_,n,_=inputs(audit())
    compare(Path(sys.argv[1]),{k:x.numpy() for k,x in data.items()},n)

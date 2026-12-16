"""Diagnostic aggregates and empirical cumulative curves. No selection or threshold search."""
from ac_eval import *
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows=read(A/'events.json')
meta=sum([read(A/f/'index.json') for f in ('initial','cd08')],[])
byid={m['id']:m for m in meta}
base=[r for r in rows if r['source']=='G']
assert len(base)==310 and len({m['physical_id'] for m in meta})==62
methods=['G','H','C','D1','D2']
actual=[]
for source in ['G','C','V2']:
    a=[m for m in meta if m['source']==source]
    q=[m for m in a if m['request']]
    u=[m for m in a if m['write_step']]
    actual.append(dict(source=source,N=len(a),final_correct=sum(m['label']==m['actual'] for m in a),
        request=len(q),request_correct=sum(m['label']==m['request'][0] for m in q),
        applied=len(u),applied_correct=sum(m['label']==m['request'][0] for m in u),
        active_B=sum(m['actual_active'] for m in a),estimated85=sum(m['estimated85'] for m in a),
        true85=sum(m['physical85'] for m in a),mismatch=sum(m['estimated85']!=m['physical85'] for m in a)))
table(A/'native.csv',actual)
print(actual)
def extra(a):
    q=[q for r in a for q in r['events']]
    return dict(**stats(a),all_requests=len(q),wrong_requests=sum(r['label']!=q['request']['label'][0] for r in a for q in r['events']),
                active_writes=sum(r['applicable'] for r in a),wrong_writes=sum(r['applicable'] and r['prediction']!=r['label'] for r in a),
                protection=sum(r['reason']=='GUARD' for r in a),
                median_depth_B=median(max(r['depth_L'],r['depth_R']) for r in a if r['label']=='B'),
                median_decision=median(r['decision_ms'] for r in a))
summary=[]
for method in methods:
    main=[r for r in base if r['method']==method]
    for key in ['all','04','08','ordinary','heavy']:
        a=[r for r in main if key=='all' or r['material']==key or (key=='04' and r['id'].startswith('b_p04')) or (key=='08' and r['id'].startswith('b_cd08'))]
        summary.append(dict(method=method,set=key,**extra(a)))
table(A/'pooled.csv',summary)
for f in ('initial','cd08'):
    a=read(A/f/'index.json')
    print(f,len(a),sum(r['raw'] for r in a),sum(r['cutoff']-r['start']+1 for r in a),sum(r['frames'] for r in a),max(r['err'] for r in a),max(r['score_err'] for r in a),
          max(r['tip_plane_difference'] for r in a),sum(r['depth_err'] for r in a),sum(r['first_C']!=r['replayed_C'] for r in a))
    print([(m['id'],m['estimated_peak'],m['physical_peak']) for m in a if m['label']=='P' and m['source']=='G' and (not m['estimated85'] or not m['physical85'])])
print(Counter((r['method'],r['source'],r['reason']) for r in rows if r['method']=='D1'))
print([(r['id'],r['first'],r['prediction']) for r in rows if r['method']=='D1' and r['id']=='b_p05_C_k_ordinary_0'])
attempts=read(D/'cd08/index.json')['attempts']
table(A/'attempts.csv',[dict(id=r['id'],family=r['family'],eligible=r['eligible'],reference=r['passage'],reason=r.get('reason'),**r['finished']) for r in attempts])
print('approach/deceleration',len({r['id'] for r in csvread(A/'prefix.csv') if r['slowing']=='True' and byid[r['id']]['source']=='G' and byid[r['id']]['label']=='P'}))
print('physical window',Counter(sum(m['evidence']<=t<m['guard'] for t in range(m['start']+m.get('phase',0),m['cutoff'],10)) for m in meta if m['source']=='G' and m['label']=='B' and m['guard'] and m['evidence']))
colors=['#64748b','#d97706','#c44059','#007669','#4563b4']
fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for axes,split in zip(axs,['fit','held']):
    for method,col in zip(methods,colors):
        a=[r for r in base if r['method']==method and r['split']==split]
        b=[r for r in a if r['label']=='B']
        for ax,z,n,limits in zip(axes,[
            [r['final_ms']/1000 for r in a if r['prediction']==r['label']],
            [max(r['depth_L'],r['depth_R']) for r in a if r['prediction']==r['label']],
            [r['margin_ms'] for r in b if r['timely']]], [len(a),len(a),len(b)],[(0,5.6),(-20,100),(0,150)]):
            xx=np.linspace(*limits,600)
            yy=[100*sum((v>=t if ax==axes[2] else v<=t) for v in z)/n for t in xx]
            ax.step(xx,yy,where='post',label=method,color=col,alpha=.88,ls='--' if method in ('H','D2') else '-',lw=2.1)
            ax.set_xlim(limits);ax.set_ylim(-2,103 if ax!=axes[2] else 52)
            ax.grid(alpha=.16);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel(('Fit / 39' if split=='fit' else 'Revisited / 23')+'   (%)')
    for ax,label in zip(axes,['Time to lock (s)','Deeper hand at decision (mm)','Minimum scheduling margin (ms)']):ax.set_xlabel(label)
for ax,t in zip(axs[0],['Correct by time / all','Correct at or below depth / all','Evidence-backed early B / all B']):ax.set_title(t)
axs[0,0].legend(ncol=2,frameon=False)
fig.suptitle('Development replay  |  5 ms compute  |  no measured stop benefit')
fig.savefig(A/'tradeoff.png',dpi=170)

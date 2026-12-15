from win_decisions import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from itertools import cycle

def figures(root):
    folder=root/'final'
    src=root/'streams'
    info=read(src/'times.json')
    pdf=csvread(folder/'episodes.csv')
    def pick(rows,**keys):return [r for r in rows if all(r[k]==v for k,v in keys.items())]
    # Keep 140 ms as a sensitivity check, distinct from the registered policy.
    alt=[]
    for k,p in read(src/'R2M50.json').items():
        r=info[k];s=dict(rules(50)['V2'],lag_frames=7)
        a=decide(s,list(range(r['start'],r['last200']+1,4)),p)
        alt.append(dict(r,hz=50,**apply(r,a)))
    table(folder/'lag140.csv',alt)
    table(folder/'lag140_summary.csv',summarize(alt,['split']))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.titlelocation':'left','axes.grid':True,'grid.alpha':.2,'font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),constrained_layout=True)
    colors=['#006e78','#c45522','#5b5296','#636d75']
    for ax,k in zip(axes.flat,['S3','S4','S5','S6']):
        r=info[k]
        for j,key in enumerate(['R2M20','R2M50']):
            p=read(src/(key+'.json'))[k]
            times=(r['start']+np.arange(len(p))*(200//int(key[-2:]))-r['cutoff'])*5
            ax.plot(times,p,'.-',ms=5,color=colors[j],label=key)
            d=pick(pdf,id=k,model=key,rule='V2')[0]
            ax.scatter(-float(d['margin_ms']),float(d['first_score']),marker='X',s=72,color=colors[j],edgecolor='white',zorder=5)
        ax.set(xlim=(-430,12),ylim=(0,1.05),xlabel='ms relative to guard',ylabel='P score')
        ax.axvline(0,color='black',lw=1)
        ax.axhline(.15,color='#666',ls=':',label='V1 block threshold')
        ax.set_title(k+'   |   '+dict(S3='bare',S4='2 cm',S5='4 cm',S6='6 cm')[k])
    axes.flat[0].legend(fontsize=8,ncol=3,loc='lower center',bbox_to_anchor=(.5,.19))
    fig.suptitle('First online traces   /   X = next command tick at first qualifying score',fontsize=14)
    fig.savefig(folder/'online.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for (model,rule),color in zip([('R2M20','V2'),('R2M50','V2'),('R2M20','V3'),('NoMemory20','V2')],colors):
        selected=pick(pdf,model=model,rule=rule,split='validation')
        label=model+' '+rule
        grid=np.arange(0,5.51,.005)
        for ax,correct in zip(axes[0],[True,False]):
            events=sorted(int(r['decision_elapsed_ms'])/1000 for r in selected if r['first']!='U' and (not correct or r['first']==r['label']))
            ax.step(grid,np.searchsorted(events,grid,side='right')/len(selected),where='post',color=color,label=label,lw=2)
            ax.set(xlabel='s from first legal input',ylim=(-.02,1.04));ax.yaxis.set_major_formatter(PercentFormatter(1))
        b=[r for r in selected if r['label']=='B']
        x=np.arange(0,205,5)
        y=[sum(r['first']=='B' and int(r['margin_ms'])>z for r in b)/len(b) for z in x]
        axes[1,0].step(x,y,where='post',color=color,lw=2,label=label)
    for m,color in zip(['R2M20','R2M50'],colors):
        data=pick(csvread(folder/'risk_absolute.csv'),model=m,split='validation')
        axes[1,1].plot([float(r['coverage']) for r in data],[float(r['selective_risk']) for r in data],'o-',ms=4,color=color,label=m)
    axes[0,0].set_title('Correct first decisions / all 26')
    axes[0,1].set_title('Decision coverage / all 26')
    axes[1,0].set_title('B decisions with strictly more lead / 18')
    axes[1,0].set(xlabel='minimum lead (ms)',ylim=(-.02,1.04))
    axes[1,1].set_title('Threshold sensitivity   /   V1')
    axes[1,1].set(xlabel='coverage',ylabel='error among decisions')
    for ax in axes[1]:ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1,1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0,1].legend(fontsize=8,loc='lower right')
    axes[1,1].legend(fontsize=8)
    fig.suptitle('Development validation   /   first commitment, no retries',fontsize=14)
    fig.savefig(folder/'curves.png',dpi=160);plt.close(fig)
    # Both curves overlap for some models; tables remain authoritative.
    for k in ['summary','lag140_summary']:
        for r in csvread(folder/(k+'.csv')):
            if k=='summary' and (r['split']=='train' or r['rule'] not in ['V2','E2']):continue
            print(r['split'],r.get('model','140ms'),*[r[j] for j in ['PC','BC','FP','FR','U','B_strict','B_post_evidence','B_extra_tick','lead_median_ms']])
    print('Precontact P',sum(r['before_contact']=='True' and r['first']=='P' for r in pdf))
    for key in ('R2M20','R2M50'):
        for s in ('validation','train','online'):
            v=pick(pdf,model=key,rule='V2',split=s)
            print(key,s,dict(__import__('collections').Counter(r['diagnosis'] for r in v)))
if __name__=='__main__':figures(Path(sys.argv[1]))

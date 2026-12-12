"""Contact-aligned, unclipped comparisons with no trajectory extrapolation."""
from pathlib import Path
import argparse
import numpy as np
from run_sim5090_v1 import read

def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt, font_manager
    fonts={x.name for x in font_manager.fontManager.ttflist}
    zh=next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if n in fonts),None)
    if zh:plt.rcParams['font.sans-serif']=[zh]
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,axs=plt.subplots(4,2,figsize=(12.4,8.3),sharex='col')
    fig.subplots_adjust(top=.833,bottom=.105,left=.09,right=.965,hspace=.19,wspace=.16)
    colors=['#ad4b25','#027b76']
    cols=['裸板  ·  前表面 0.72 m','S4  ·  帘后 20 mm'] if zh else ['Bare board at 0.72 m','S4, 20 mm gap']
    names=['手部净法向力   N','电机目标差   rad','机身前后位移   mm','机身角速率   rad/s'] if zh else ['Hand net normal force (N)','Target gap (rad)','Root x shift (mm)','Root angular speed (rad/s)']
    for j,paths in enumerate([(args.bare_before,args.bare_after),(args.s4_before,args.s4_after)]):
        axs[0,j].set_title(cols[j],loc='left',fontweight='bold',pad=10,color='#15334b',size=13)
        for idx,run in enumerate(paths):
            m=read(run/'recovery_metrics.json')
            x=np.load(run/'control_50hz.npz')
            d=np.load(run/'standing_trace.npz')
            start=m['first_rigid_hand_force_s']
            t=d['time_s']-start
            u=x['t']-start
            force=np.linalg.norm(d['hand_net_normal_force_w'],axis=2).max(1)
            gap=np.max(abs(x['ref']+x['residual']-x['cmd'][:,15:]),axis=1)
            dx=(d['root'][:,0]-d['root'][np.argmin(abs(t)),0])*1000
            w=np.linalg.norm(d['root'][:,10:],axis=1)
            for i,(tt,data) in enumerate([(t,force),(u,gap),(t,dx),(t,w)]):
                a=axs[i,j]
                a.set_facecolor('#f3f6f9')
                a.grid(axis='y',color='white',linewidth=1.15)
                a.set_axisbelow(True)
                a.tick_params(colors='#3c5669',length=0,pad=5)
                a.plot(tt,data,c=colors[idx],lw=1.45,alpha=.96)
                a.axvline(m['reverse_s']-start,c=colors[idx],lw=.94,ls=(0,(3,3)))
                a.set_xlim(-.32,13.5 if j==0 else 3.2)
                if i!=2:a.set_ylim(bottom=0)
                if idx==1 and not j:a.set_ylabel(names[i],color='#203849',labelpad=8,fontsize=10)
        axs[-1,j].set_xlabel('相对首次手部受力的时间   s' if zh else 'Time from first hand force (s)',labelpad=7)
    fig.text(.09,.935,'刚性受阻后的卸载与恢复' if zh else 'Load relief and recovery after rigid contact',weight='bold',size=19,color='#132f45')
    fig.text(.095,.896,'虚线标注参考反向。曲线在各自的实测终点结束，两个工况的时间轴不同。' if zh else 'Dashed lines mark reversal. Each trace ends at its last recorded sample. Axes differ by case.',size=10,color='#456074')
    fig.text(.785,.934,'R4',weight='bold',size=14,color=colors[0])
    fig.text(.857,.934,'COUPLED V3',weight='bold',size=14,color=colors[1])
    fig.savefig(args.out,dpi=170)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['bare_before','bare_after','s4_before','s4_after','out']:p.add_argument(k,type=Path)
    plot(p.parse_args())

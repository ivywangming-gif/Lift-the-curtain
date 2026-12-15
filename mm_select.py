"""Finite rule calibration on Train families only, followed by paired A/B/C diagnostic."""
from mm_eval import *

def freeze(out):
    x=streams(out)
    gap=np.array(read(out/'audit.json')['fixture_gap_mm'])
    opts=[]
    for model,path in [('B','study/streams/R2M20.json'),('C',out/'tuned_scores.json')]:
        s=read(path)
        for decel in (.005,.010):
            for drop in (1.5,2.0):
                rule=dict(RULE,version='R2M90_SEQUENCE_2',mean_loss=decel,logit_drop=drop)
                rows=[replay(k,x[k],s[k],model,gap,rule=rule) for k,v in TIMES.items() if split(v)=='rule']
                h=stats(rows)
                # Priority: no false release, fewer rejections, supported opportunities, remaining time.
                loss=(h['BP'],h['PB'],-h['post_B'],-h['paired'],-h['mean_margin_all_B'],model=='C',-drop,-decel)
                opts.append(dict(model=model,rule=rule,loss=loss,**h))
    best=min(opts,key=lambda v:v['loss'])
    write(out/'calibration.json',opts);write(out/'chosen.json',best)
    print('selected',best['model'],best['rule'],best['loss'])
    (out/'single_step').mkdir(exist_ok=True)
    evaluate(out,best['rule'],out/'single_step')
    final=dict(best['rule'],version='R2M90_SEQUENCE_3')
    write(out/'locked.json',final)
    evaluate(out,final)
if __name__=='__main__':freeze(Path(sys.argv[1]))

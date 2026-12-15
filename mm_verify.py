"""Fast, read-only integrity and bookkeeping checks. No simulator."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from mm_native import contract,Observer
from mm_policy import Binary
from collections import Counter
here=Path(__file__).resolve().parent
def rows(path):
    with (here/path).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def main():
    for line in (here/'R2M_90MM_SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ',1)
        with (here/p).open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==h,p
    c=contract()
    assert len(c['feature_names'])==len(c['mean'])==len(c['std'])==241
    index=rows('mm90/coverage.csv')
    dev={r['id']:r for r in index if r['part']!='online'}
    assert (len(index),len(dev))==(154,145)
    assert len({r['family'] for r in dev.values()})==30
    for r in dev.values():
        assert (r['label']=='P')==bool(r['reach20_90'])
    cases=rows('mm90/aligned/episodes.csv')
    assert len(cases)==435
    for summary in rows('mm90/aligned/split.csv'):
        subset=[r for r in cases if r['method']==summary['method'] and r['split']==summary['split']]
        assert len(subset)==len(set(r['id'] for r in subset))==int(summary['N'])
        assert all(r['prediction'] in c['labels'] and r['applied_step']==r['stopped_step']=='' for r in subset)
        for key in ['PP','PB','BP','BB']:
            assert sum(r['label']+r['prediction'][0]==key for r in subset)==int(summary[key])
        for r in subset:
            if r['prediction']=='PASSABLE':
                assert min(float(r['decision_depth_mm_'+h]) for h in 'LR')>=85
            if r['post_strict']=='True':
                assert r['active']=='True' and r['prediction']=='BLOCKED' and int(r['margin_ms'])>0 and int(r['after_ms'])>=0
            if r['active']=='False':assert r['prediction']=='BLOCKED' and r['strict']=='False'
    Observer([.34,0,0],[1,0,0],10)
    s=Binary(c['decision'])
    x=np.zeros(241,dtype='f');x[234]=x[-1]=1
    for t in [1,11,21]:assert s.tick(t,.99,x,[91,80]) is None
    assert s.tick(31,.99,x,[91,86])['label']=='PASSABLE'
    assert s.tick(41,.01,x,[91,86])['label']=='PASSABLE'
    assert Binary(c['decision']).tick(1,.1,x,[91,90])['reason']=='TARGET'
    print('PASS',json.loads((here/'R2M_90MM_DECISION_CONTRACT_V1.json').read_bytes())['algorithm_sha256'],'| 145 episodes x 3, locked binary decisions and package hashes')
if __name__=='__main__':main()

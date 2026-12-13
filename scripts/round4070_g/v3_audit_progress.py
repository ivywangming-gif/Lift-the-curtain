"""Local CPU audit of completed jobs. Never reopen Kit or enqueue work here."""
import sys, time, json
from pathlib import Path
from v3_manifest import DATA,OUT,collect,read,write
from v3_clock import timing
from v3_features import INHERITED

if __name__=='__main__':
    target=Path(sys.argv[1]).resolve();target.mkdir(exist_ok=True,parents=True)
    prior=set();plan=read(DATA/'dev_plan.json')
    while True:
        complete=set(p.parent.name for p in DATA.glob('*/finished.json'))
        if complete!=prior:
            time.sleep(3)
            rows=collect(target)
            good=[r for r in rows if r['usable']];unknown=[r for r in rows if r.get('accounting')=='DEVELOPMENT_PROBE' and r['reference']=='U']
            counts={k:sum(i['reference']==k for i in good) for k in ('P','B')}
            info=dict(finished=len(complete),native_total_steps=sum(i.get('native_steps') or 0 for i in rows),
                eligible=counts,probes_pending_or_unresolved=len(unknown),audit_errors=[i['id'] for i in rows if i.get('audit_error')],
                not_clean=[i['id'] for i in rows if i.get('outcome')!='CLEAN'],
                cases_remaining=[k for k in plan if k not in complete],raw=str(DATA))
            write(target/'progress.json',info)
            print(time.strftime('%H:%M:%S'),sorted(complete-prior),counts,'unresolved',len(unknown),'audit errors',info['audit_errors'],flush=True)
            if not info['cases_remaining']:break
            prior=complete
        if (DATA/'pause_requested').exists() or (OUT/'stop_audit').exists():break
        time.sleep(30)

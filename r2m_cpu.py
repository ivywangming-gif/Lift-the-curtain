"""Windows/Linux CPU verification, reconstruction, streaming replay and training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'cpu'),str(ROOT/'source')]
from v3_features import read,sha,write


def check(value, reason):
    if not value:raise ValueError(str(reason))


def verify_data(data):
    files=read(ROOT/'registry/data_sha256.json')
    for key,digest in files.items():
        p=data/Path(key).relative_to('data')
        check(sha(p)==digest,p)
    print('Verified data files',len(files),flush=True)


def extract(archive,data):
    meta=read(ROOT/'registry/archive.json')
    with archive.open('rb') as f:
        check(hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256'],'BAD_ARCHIVE')
    files=read(ROOT/'registry/data_sha256.json')
    check(not data.exists(),'Use a new destination for extraction')
    with zipfile.ZipFile(archive) as z:
        check(sorted(z.namelist())==sorted(files),'UNEXPECTED_MEMBERS')
        for key,digest in files.items():
            p=(data/Path(key).relative_to('data')).resolve()
            check(p.is_relative_to(data),key)
            buf=z.read(key)
            check(hashlib.sha256(buf).hexdigest()==digest,key)
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb') as f:f.write(buf)
    print('Extracted and verified',len(files),'files')


def extract_parts(data):
    parts=read(ROOT/'registry/volumes.json')
    with tempfile.TemporaryDirectory() as directory:
        archive=Path(directory)/'data.zip'
        with archive.open('xb') as out:
            for name,digest in sorted(parts.items()):
                p=ROOT/'volumes'/name
                buf=p.read_bytes()
                check(hashlib.sha256(buf).hexdigest()==digest,name)
                out.write(buf)
        extract(archive,data)


def manifest(data):
    source=next((ROOT/'registry').glob('COUPLED_V3_SUPERVISION_CANONICAL*.json'))
    split=read(ROOT/'registry/splits.json')
    check(sha(source)==split['canonical_sha256'],source)
    canonical=read(source)
    entries={r['id']:r for r in split['episodes']}
    check(len(entries)==145 and sorted(entries)==sorted(canonical['eligible']),'ELIGIBILITY_CHANGED')
    result=[]
    for r in canonical['attempts']:
        if not r.get('usable'):continue
        name=r['id']
        ref=entries[name]
        check(r['family'] in split['families'][r['split']] and ref['label']==r['reference'],name)
        folder=data/'episodes'/name
        r['raw']=str(folder)
        r['history']['observations_path']=str(folder/'20hz.npz')
        r['history']['source_legal_index']['path']=str(folder/'200hz/index.json')
        result.append(r)
    check(len(result)==145,'WRONG_ROW_COUNT')
    return dict(attempts=result,source_sha256=sha(source))


def rebuild(folder,protocol,cp,fk,cutoff=None,periods=(10,)):
    import numpy as np
    from sim5090_core_v4_online import CausalFeatureStream
    index=read(folder/'index.json')
    streams={p:CausalFeatureStream(cp['feature_names'],cp['feature_groups'],index['joint_names'],fk,
        {'fixed_tip_offsets_m':protocol['fixed_tip_offsets_m']},sample_period_steps=p) for p in periods}
    outputs={p:[] for p in periods}
    previous=None
    for c in index['chunks']:
        path=folder/Path(c['path'].replace('\\','/')).name
        check(sha(path)==c['sha256'],path)
        with np.load(path,allow_pickle=False) as z:
            steps=z['step']
            times=z['time']
            check(len(steps)==c['samples'] and np.all(np.diff(steps)==1) and
                  np.allclose(np.diff(times),.005,rtol=0,atol=1e-7),path)
            if previous is not None:check(steps[0]==previous[0]+1 and abs(times[0]-previous[1]-.005)<1e-7,path)
            previous=(steps[-1],times[-1])
            active=np.isin(z['phase'],['ADVANCE','HOLD'])
            if cutoff is not None:active &= steps<=cutoff
            if not active.any():continue
            legal={k:z[k] for k in ('step','time','phase','own_pose','fk','q','qdot','q_cmd','upper_ref',
                'effort','imu_ang_vel','gravity','own_velocity','own_height','base_command','planned_upper','candidate','valid')}
            for i in np.flatnonzero(active):
                row={k:v[i] for k,v in legal.items()}
                for p,encoder in streams.items():
                    x=encoder.observe(row)
                    if x is not None:outputs[p].append((int(steps[i]),float(times[i]),x))
    return outputs


def replay(data,all_histories):
    import numpy as np
    import torch
    from sim5090_falcon_foundation import ArmKinematics
    from v3_shadow import load_network
    from v3_pointgoal_policy import simulate
    from v3_train import stream,matched
    digest=read(ROOT/'registry/POINTGOAL_A2_CALIBRATED_POLICY_V1.json')
    model=ROOT/'training/r2m_dev.pt'
    check(sha(model)==digest['checkpoint_sha256'],'CHECKPOINT_MISMATCH')
    net,cp=load_network(model)
    fk=ArmKinematics(ROOT/'source/g1.urdf')
    meta=manifest(data)
    check(meta['source_sha256']==cp['manifest_sha256'],'CHECKPOINT_MANIFEST_CHANGED')
    inputs,_,pairs,_=matched(meta['attempts'])
    check(len(inputs)==145 and len(pairs)==205,'PAIR_MISMATCH')
    count=0
    worst=0.
    with torch.inference_mode():
        for trial in read(ROOT/'online/summary.json'):
            scene=trial['scene']
            if scene=='S0':
                check(trial['frames']==0 and trial['applied'] is None,'FALSE_S0_DECISION')
                continue
            folder=ROOT/'online'/scene
            actual=read(folder/'pointgoal_r2m.json')
            rows=rebuild(data/'online'/scene/'200hz',read(folder/'protocol.json'),cp,fk)[10]
            check([t[0] for t in rows]==[r['step'] for r in actual['rows']],scene)
            scores=stream(net,torch.from_numpy(np.stack([t[2] for t in rows])))
            error=float(np.max(abs(scores-[r['score_P'] for r in actual['rows']])))
            check(error<=2e-6,('SCORE_MISMATCH',scene,error))
            worst=max(worst,error)
            decision=simulate([dict(step=t[0],score_P=float(p)) for t,p in zip(rows,scores)],digest['rule'])
            first=actual['first_threshold'] or dict(decision='UNDECIDED')
            check(all(first.get(k)==decision.get(k) for k in ('frame','decision','step')),scene)
            applied=actual['applied']
            check(applied==trial['applied'],scene)
            if applied:
                check(trial['retract_reason']=='R2M_'+applied['decision'] and
                      trial['cutoff']==applied['command_step']==trial['branch']['step'] and
                      (applied['command_step']-applied['step'])*5==applied['delay_ms'],scene)
            else:check(trial['branch']['decision']=='UNDECIDED' and not trial['model_blocked'],scene)
            count+=len(rows)
    check(count==718,'WRONG_ONLINE_CLOCK_COUNT')
    print('Online ticks',count,'max absolute probability error',worst,flush=True)
    if not all_histories:return
    maxima={10:0.,4:0.}
    counts={10:0,4:0}
    for r in meta['attempts']:
        folder=Path(r['raw'])
        rebuilt=rebuild(folder/'200hz',read(folder/'protocol.json'),cp,fk,r['history']['cutoff_step'],(10,4))
        for stride,file in [(10,folder/'20hz.npz'),(4,data/'clock50/histories_50hz'/(r['id']+'.npz'))]:
            with np.load(file,allow_pickle=False) as saved:
                rows=rebuilt[stride]
                check(np.allclose(saved['timestamps'],[t[1] for t in rows],rtol=0,atol=1e-6),file)
                if stride==4:check(np.array_equal(saved['physics_steps'],[t[0] for t in rows]),file)
                err=float(np.max(abs(saved['observations']-np.stack([t[2] for t in rows]))))
                check(err<3.1e-6,(file,err))
                maxima[stride]=max(maxima[stride],err)
                counts[stride]+=len(rows)
    print('Rebuilt 145 histories at 20 and 50 Hz. Frames by stride',counts,'max errors',maxima)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['unpack','verify','replay','rebuild','train'])
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'new_training')
    args=parser.parse_args()
    data=args.data.resolve()
    if args.mode=='unpack':
        if args.archive is None:return extract_parts(data)
        return extract(args.archive,data)
    verify_data(data)
    if args.mode=='verify':return
    if args.mode=='train':
        from v3_train import train
        args.out.mkdir(exist_ok=False,parents=True)
        source=args.out/'resolved_manifest.json'
        write(source,manifest(data))
        return train(source,args.out/'run')
    replay(data,args.mode=='rebuild')


if __name__=='__main__':main()

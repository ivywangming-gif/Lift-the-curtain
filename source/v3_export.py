"""Windows release builder. Publish an allowlist only. Preserve the original workspace."""
from pathlib import Path
import csv, hashlib, io, json, re, sys, zipfile
import numpy as np
from v3_features import BASE, DATA, OUT, ROOT, LIB, INHERITED, locate, read, sha

PUB=ROOT/'reports/release/v3'
PKG=ROOT/'handover/v3'
WIN=Path('C:/Robotics/Lift-the-curtain')
FALCON=Path('C:/Robotics/FALCON-upstream')
R=ROOT.parent.parent/'outputs/R2M'
DEV=R/'development'
URDF='external_inputs/falcon/g1_29dof_fakehand.urdf'
VIS='external_inputs/rgbd_models_v1'
OLD='outputs/recovery/'
SECRET=re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{24,}|(?i:authorization:\s*bearer|[?&](?:X-Amz-Signature|access_token)=|C:[\\/]+Users[\\/]+)')

def portable(x):
    if isinstance(x,dict):return {portable(k):portable(v) for k,v in x.items()}
    if isinstance(x,list):return [portable(i) for i in x]
    if not isinstance(x,str):return x
    v=x.replace('\\','/')
    if v.endswith('g1_29dof_fakehand.urdf'):return URDF
    for src,to in [(ROOT,''),(WIN,''),(FALCON,'external_inputs/falcon/'),(R.parent,'evidence/'),(Path('C:/conda_envs/isaaclab'),'ISAAC_ENV/')]:
        if v.lower().startswith(src.as_posix().lower()+'/'):return to+v[len(src.as_posix())+1:]
    return v if ':/' in v else x

def encode(x):return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def checked(data,key):
    if SECRET.search(data):raise ValueError('Unportable or sensitive content: '+key)
    return data

def index(name,x):
    PUB.mkdir(parents=True,exist_ok=True)
    (PUB/name).write_bytes(checked(encode(x),name))

def manifests():
    for old,new in [(DEV/'manifest.json','manifest.json'),(R/'pilot_manifest.json','pilot_manifest.json')]:
        m=portable(read(old))
        m['path_base']='repository root'
        m['windows_source_sha256']=sha(old)
        for row in m['attempts']:
            if 'history' in row:
                f=ROOT/row['raw']/'legal_proprio_200hz/index.json'
                row['history']['source_legal_index']['sha256']=digest(encode(portable(read(f))))
        index(new,m)
    print('Eligible',len(read(PUB/'manifest.json')['eligible']))

class Pack:
    def __init__(self,name):
        PKG.mkdir(parents=True,exist_ok=True)
        self.path=PKG/(name+'.zip')
        self.zip=zipfile.ZipFile(self.path.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2)
        self.entries={}
    def add(self,f,key=None,remap=True,obj=None):
        f=Path(f)
        key=key or f.relative_to(ROOT).as_posix()
        if key in self.entries:raise ValueError(key)
        data=f.read_bytes()
        b=encode(obj) if obj is not None else encode(portable(read(f))) if remap and f.suffix=='.json' else data
        checked(b,key)
        if f.suffix=='.npz':
            with zipfile.ZipFile(io.BytesIO(b)) as inner:
                for item in inner.namelist():checked(inner.read(item),key)
        self.entries[key]=dict(bytes=len(b),sha256=digest(b),original_sha256=digest(data))
        info=zipfile.ZipInfo(key)
        info.compress_type=zipfile.ZIP_STORED if f.suffix in ('.npz','.pt') else zipfile.ZIP_DEFLATED
        self.zip.writestr(info,b)
    def finish(self):
        self.zip.close()
        tmp=self.path.with_suffix('.partial')
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        if self.path.exists():
            if sha(tmp)!=sha(self.path):raise FileExistsError(self.path)
            tmp.unlink()
        else:tmp.rename(self.path)
        name=self.path.stem
        index(name+'.files.json',self.entries)
        print(name,len(self.entries),self.path.stat().st_size,sha(self.path),flush=True)

def assets():
    base=read(R/'baseline.json')
    for k,h in base['source_files'].items():assert sha(k)==h,k
    p=Pack('runtime')
    for key in base['source_files']:
        f=Path(key)
        if f.suffix=='.usd':p.add(f,'external_inputs/g1_5090_generated/'+f.relative_to(WIN/'assets/generated').as_posix())
        elif f.suffix=='.urdf':p.add(f,URDF)
        elif f.suffix=='.py':p.add(f,'external_inputs/windows_calibration/'+f.name)
        elif f.name==LIB.name:p.add(f,'external_inputs/windows_calibration/'+f.name,False)
        else:p.add(f,remap=False)
    for key,h in read(ROOT/LIB)['source_files'].items():
        assert sha(ROOT/key)==h
        p.add(ROOT/key,'external_inputs/windows_calibration/'+key,False)
    p.add(FALCON/'LICENSE','external_inputs/falcon/LICENSE')
    for f in sorted((BASE/'inputs').glob('*.json')):p.add(f)
    for key in INHERITED:
        for file in ('scene.json','protocol.json','camera.json'):
            path=BASE/key/file
            if path.is_file():p.add(path)
    p.finish()
    vision=read(ROOT/VIS/'MODEL_MANIFEST.json')
    for model in vision['models']:
        for key in model['files']:
            f=Path(model['path'])/key
            assert sha(f)==model['files'][key]['sha256']
    index('vision.json',portable(vision))
    index('environment.json',portable({k:base[k] for k in ('commit','tree','parent','python','packages','gpu','solver','timing','previous_verified','runs','all_recovery_files')}))

def histories():
    p=Pack('histories')
    m=read(PUB/'manifest.json')
    p.add(DATA/'dev_plan.json')
    for row in m['attempts']:
        name=row['id'];run=locate(name)
        for f in ('registration.json','started.json','scene.json','protocol.json','camera.json','gpu.csv'):
            path=run.parent/f
            if path.exists():p.add(path)
        for f in ('run_config.json','core_trial_result.json','standing_result.json','effective_scene.json',
                  'asset_evidence.json','ordinary_skill_result.json','feedback_navigation.json','recovery_metrics.json',
                  'core_initial_rigid_clearance.json','path_timing_contract.json','control_50hz.npz',
                  'solver_parameter_readback.json','core_native_material_readback.json','recovery_faces.npy',
                  'scene.usd','summary.json','failure.json','ordinary_progress.json','core_navigation_map.json'):
            if (run/f).exists():
                p.add(run/f)
        for f in sorted((run/'legal_proprio_200hz').glob('*')):
            if f.suffix in ('.npz','.json'):p.add(f)
        for f in sorted((OUT/name).glob('*')):
            if f.suffix in ('.npz','.json'):
                payload=None
                if f.name=='timing.json':
                    payload=portable(read(f));payload['history']=row['history']
                p.add(f,obj=payload)
    for name in ('pilot12','final_dev'):
        for f in sorted((R/name).glob('*')):
            if f.suffix in ('.json','.pt','.csv'):p.add(f,'evidence/'+name+'/'+f.name,False)
    p.finish()

def geometry():
    # Include original source chunks intersecting ADVANCE, never re-encode the samples.
    for group in ('a','b','c','d','p'):
        p=Pack('geometry_'+group)
        for r in read(PUB/'manifest.json')['attempts']:
            if r['accounting']!='DEVELOPMENT_PROBE' or not r['id'].startswith(group+'_'):continue
            run=locate(r['id']);g=run/'geometry_audit_states'
            idx=read(g/'index.json');chunks=[]
            for item in idx['chunks']:
                f=g/Path(item['path']).name
                assert sha(f)==item['sha256']
                with np.load(f) as arr:t=arr['time_s']
                if max(t)<14.005-1.e-7 or min(t)>r['end_s']+1.e-7:continue
                p.add(f);chunks.append(portable(item))
            idx.update(chunks=chunks,export_scope='Only complete chunks intersecting active advance')
            p.add(g/'index.json',obj=idx)
        p.finish()

def replay_pack():
    # The actor is materialized from the verified ONNX, with no optimizer or training.
    import torch
    from xml.etree import ElementTree
    from sim5090_falcon_skill_model import FalconSkillActor
    onnx=ROOT/'external_inputs/falcon/g1_29dof.onnx'
    actor,parity=FalconSkillActor.warm_start(onnx,'cpu',zero_upper=False)
    model=R/'frozen_falcon_state.pt'
    if not model.exists():
        torch.save(dict(state_dict=actor.state_dict(),source=sha(onnx),zero_upper=False),model)
    restored=torch.load(model,weights_only=True,map_location='cpu')
    assert restored['source']==sha(onnx)
    assert all(torch.equal(v,restored['state_dict'][k]) for k,v in actor.state_dict().items())
    p=Pack('replay')
    p.add(model,'external_inputs/falcon/frozen_falcon_state.pt')
    urdf=Path(read(BASE/'inputs/bank.json')['urdf'])
    for k in sorted({i.get('filename') for i in ElementTree.parse(urdf).iter('mesh')}):
        assert k.startswith('meshes/') and '..' not in k
        p.add(urdf.parent/k,'external_inputs/falcon/'+k)
    for k in ('S4_R4.mp4','S4_V3.mp4','S6_V3.mp4','bare_072_V3.mp4'):
        p.add(R.parent/k,'evidence/videos/'+k)
    for name in INHERITED:
        d=locate(name)
        for file in ('control_50hz.npz','run_config.json','core_trial_result.json','recovery_metrics.json','standing_result.json',
                     'path_timing_contract.json','feedback_navigation.json','core_navigation_map.json','ordinary_skill_result.json',
                     'standing_trace.npz','native_body_inventory.json','core_initial_rigid_clearance.json','recovery_faces.npy'):
            if (d/file).exists():p.add(d/file)
        for f in sorted((d/'legal_proprio_200hz').glob('*')):p.add(f)
        for f in sorted((OUT/name).glob('*')):
            if f.suffix in ('.npz','.json'):p.add(f)
        if name=='s4_v3':
            for f in sorted((d/'geometry_audit_states').glob('*')):p.add(f)
    for r in read(PUB/'manifest.json')['attempts']:
        if r['mode']=='A1-Passage':p.add(locate(r['id'])/'standing_trace.npz')
    print('Torch parity',parity,sha(model))
    p.finish()


def catalog():
    names=['runtime','histories','replay']+['geometry_'+i for i in 'abcdp']
    index('downloads.json',{n:dict(path='handover/v3/'+n+'.zip',bytes=(PKG/(n+'.zip')).stat().st_size,
          sha256=sha(PKG/(n+'.zip'))) for n in names})

if __name__=='__main__':
    for cmd in sys.argv[1:]:
        dict(replay=replay_pack,manifests=manifests,assets=assets,histories=histories,geometry=geometry,catalog=catalog)[cmd]()

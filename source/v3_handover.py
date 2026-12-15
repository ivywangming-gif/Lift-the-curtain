"""Portable extraction, independent replay and single-case Native staging.

Never silently trust a second platform's collision calibration or replace a run.
Run from the checkout root. All archive paths are checkout relative.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PUB=ROOT/'reports/release/v3'
WIN=ROOT/'external_inputs/windows_calibration'
LIB=Path('outputs/round4070_comprehensive_traversability/sim5090_v2/native_calibration01/native_collision_library_5090.json')
USD=ROOT/'external_inputs/g1_5090_generated/g1_29dof_falcon_rubberhand.usd'

def read(p):
    return Path(p).read_bytes().decode('utf-8-sig')

def obj(p):
    return json.loads(read(p))

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def below(root,key):
    dest=(root/key).resolve()
    if not dest.is_relative_to(root.resolve()):raise ValueError(key)
    return dest

def ensure(p,data):
    if p.exists():
        if p.read_bytes()!=data:raise FileExistsError(p)
        return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(data)

def unpack(groups):
    for name,meta in obj(PUB/'downloads.json').items():
        if 'all' not in groups and name not in groups:continue
        path=ROOT/meta['path']
        if sha(path)!=meta['sha256']:raise ValueError('Check Git LFS download: '+str(path))
        entries=obj(PUB/(name+'.files.json'))
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist())==sorted(entries)
            for k,v in entries.items():
                data=z.read(k)
                assert len(data)==v['bytes'] and hashlib.sha256(data).hexdigest()==v['sha256'],k
                ensure(below(ROOT,k),data)
        print('verified',name,len(entries))

def verify(geometry):
    import numpy as np
    import v3_features as vf
    import v3_physics as vp
    from v3_manifest import reference,passage_proof
    m=obj(PUB/'manifest.json')
    rows=[r for r in m['attempts'] if r['usable']]
    assert [r['id'] for r in rows]==m['eligible']
    with tempfile.TemporaryDirectory() as d:
        vf.OUT=vp.OUT=Path(d)
        vp.LIB=WIN/LIB.name
        for r in rows:
            k=r['id']
            assert sha(r['history']['observations_path'])==r['history']['observations_sha256']
            assert sha(r['executed'])==r['executed_sha256']
            t=vf.replay(k)
            assert t['samples']==r['sample_count'] and t['controller_end']==r['controller_end']
            for fname in ('native_probe_prefix.npz','executed_50hz.npz'):
                a=vf.OUT/k/fname
                b=Path(r['timing']).parent/fname
                with np.load(a) as x,np.load(b) as y:
                    assert sorted(x.files)==sorted(y.files)
                    for col in x.files:
                        if x[col].dtype.kind=='f':
                            np.testing.assert_allclose(x[col],y[col],atol=3.e-6,rtol=0)
                        else:np.testing.assert_array_equal(x[col],y[col])
            if geometry:
                raw=Path(r['raw'])
                ph=vp.interaction(k)
                assert ph['interaction_ok']
                np.testing.assert_allclose(ph['hand_local_dx_mm'],r['interaction']['hand_local_dx_mm'],atol=.001)
                label,source,proof=reference(raw)
                if label=='U':
                    label,source,proof=passage_proof(raw,vf.locate(k+'_ref'))
                    item=obj(PUB/'histories.files.json')[Path(proof['source'],'ordinary_skill_result.json').relative_to(ROOT).as_posix()]
                    assert proof['result_sha256']==item['sha256']
                    assert item['original_sha256']==r['proof']['result_sha256']
                else:assert ph['independent_rigid_evidence']
                assert (label,source)==(r['reference'],r['label_source'])
    print('replayed',len(rows),'physical recheck',geometry)

def check_models():
    import torch
    import v3_train as tr
    import numpy as np
    import csv
    torch.set_num_threads(1)
    for name,manifest in [('pilot12','pilot_manifest.json'),('final_dev','manifest.json')]:
        folder=ROOT/'evidence'/name
        report=obj(folder/'diagnostics.json')
        cp=folder/report['checkpoint']
        assert sha(cp)==report['sha256']
        model=torch.load(cp,weights_only=True,map_location='cpu')
        m=obj(PUB/manifest)
        assert model['manifest_sha256'] in (sha(PUB/manifest),m['windows_source_sha256'])
        net=tr.make_model('R2-M',model['feature_names'],model['feature_groups'],model['mean'],model['std'])
        net.load_state_dict(model['model']);net.eval()
        with (folder/'scores.csv').open(encoding='utf-8-sig') as f:scores=list(csv.DictReader(f))
        with torch.inference_mode():
            for r in m['attempts']:
                if not r['usable']:continue
                with np.load(r['history']['observations_path']) as z:
                    assert z['feature_names'].tolist()==model['feature_names']
                    prob=tr.stream(net,torch.from_numpy(z['observations']))
                np.testing.assert_allclose(prob,[float(x['score_P']) for x in scores if x['id']==r['id']],atol=2.e-5,rtol=0)
        print('checkpoint replay',name,len(scores))

def compare_morphology(native,windows):
    import numpy as np
    if len(native['parts'])!=len(windows['parts']):raise ValueError('Part count')
    for actual,ref in zip(native['parts'],windows['parts']):
        for key in ('body_name','body_index','shape_prim_path','type','evidence_mode'):
            if actual[key]!=ref[key]:raise ValueError('Incompatible calibration: '+key)
        for key in ('vertices_body_m','planes_body_m','radius_m','half_height_m','center_body_m','axis_body'):
            if key in ref:
                np.testing.assert_allclose(actual[key],ref[key],atol=1.e-6,rtol=0,err_msg=key)


def rebind_bank(cmd,files,dest,host):
    # Bind the unchanged references only after comparing the entire collision model.
    src=files['foundation_bank']
    bank=obj(src)
    if bank['native_library_sha256']!=sha(WIN/LIB.name):raise ValueError('Unexpected bank identity')
    bank['native_library_sha256']=sha(ROOT/LIB)
    target=dest/'host_bank.json'
    ensure(target,json.dumps(bank,indent=2).encode())
    record=dict(source_bank=sha(src),relocated_bank=sha(target),
                source_library=sha(WIN/LIB.name),calibrated_library=sha(host/LIB),
                relocated_library=sha(ROOT/LIB),sole_changed_bank_field='native_library_sha256')
    ensure(dest/'host_binding.json',json.dumps(record,indent=2).encode())
    cmd[cmd.index('--foundation-bank')+1]=str(target)


def bind(host):
    # Use only an independently calibrated local host library. Never substitute
    # the Windows module digest or trust a library simply because its name matches.
    src=host.resolve()
    lib=obj(src/LIB);windows=obj(WIN/LIB.name)
    for key in ['body_names','native_collision_shape_count','status']:
        if lib[key]!=windows[key]:raise ValueError('Native library mismatch: '+key)
    compare_morphology(lib,windows)
    binding=lib['runtime_physx_binding']
    if sha(binding['module_path'])!=binding['module_sha256']:raise ValueError('Host PhysX changed')
    if sys.platform.startswith('linux') and not binding['module_path'].endswith('.so'):
        raise ValueError('Requires calibrated Linux PhysX module')
    verifier=HERE/'physics_native_bind.py'
    if sha(verifier)!=lib['verifier_source_sha256']:
        verifier=WIN/'physics_native_bind_verifier_v3.py'
        if sha(verifier)!=lib['verifier_source_sha256']:raise ValueError('Host verifier mismatch')
        os.environ['LTC_CALIBRATION_VERIFIER']=str(verifier)
    else:os.environ.pop('LTC_CALIBRATION_VERIFIER',None)
    here={sha(f):str(f.resolve()) for f in USD.parent.rglob('*.usd')}
    if sorted(here)!=sorted(lib['source_asset_layers'].values()) or sorted(here)!=sorted(windows['source_asset_layers'].values()):
        raise ValueError('Recalibrate using the supplied five G1 layers')
    relocated_layers={here[h]:h for h in here}
    for k,h in lib['source_files'].items():
        f=below(src,k)
        if sha(f)!=h:raise ValueError(k)
        ensure(below(ROOT,k),f.read_bytes())
    if src==ROOT:
        if lib['source_asset_layers']!=relocated_layers:
            raise ValueError('Local calibration is not bound to this checkout')
    else:
        lib['source_asset_layers']=relocated_layers
        ensure(ROOT/LIB,json.dumps(lib,indent=2).encode())
    os.environ['LTC_G1_USD']=str(USD)
    print('host calibration',sha(src/LIB),'relocated',sha(ROOT/LIB))

def single(key,host,execute,video=False,a2_probe=False,attempt=1,terminal_heading=False,study=None):
    from recovery_launcher import prepare
    from v3_design import configure,jobs
    from types import SimpleNamespace
    from v3_features import locate
    job=jobs().get(key)
    inherited={'bare_v3':'legacy','s4_v3':'S4','s5_v3':'S5','s6_v3':'S6','s1_final_v3':'S1','s2_final_v3':'S2'}
    inherited.update(paired_bare_v3='legacy',paired_s4_v3='S4',repeat_s6_v3='S6',empty='empty')
    if key not in inherited and not job:raise ValueError(key)
    if a2_probe and key not in ('s1_final_v3','s2_final_v3','s4_v3'):
        raise ValueError('A2 RGB-D verification is registered for S1, S2 and S4')
    if terminal_heading and (a2_probe or key not in ('s1_final_v3','s2_final_v3')):
        raise ValueError('Terminal-heading evaluation requires a passage reference run')
    passage=job['passage'] if job else key.startswith(('s1_','s2_'))
    if passage:
        for m in obj(PUB/'vision.json')['models']:
            for k,v in m['files'].items():
                if sha(Path(m['path'])/k)!=v['sha256']:raise ValueError(k)
    src=locate(key).parent
    original_run=src/'native/run_config.json'
    archived=obj(original_run) if original_run.is_file() else None
    aligned=key not in ('bare_v3','paired_bare_v3')
    seed=8502 if key in ('paired_bare_v3','paired_s4_v3','repeat_s6_v3') else 8501
    if archived:
        assert archived['seed']==seed
        assert Path(archived['initial_pose']).name==('initial_aligned.json' if aligned else 'initial.json')
        assert archived['ordinary_test']==('workflow' if passage else 'reach')
    cfg=SimpleNamespace(scene=job['template'] if job else inherited[key],passage=passage,
        seed=seed,aligned=aligned,stationary_map=passage,historical=None,variant='COUPLED_V3',walk=False,limit=None)
    if host:bind(host)
    if execute and not host:raise ValueError('Require --host with independently calibrated source checkout')
    run_id=key+('_a2' if a2_probe else '')+('_heading' if terminal_heading else '')+(f'_attempt{attempt}' if attempt>1 else '')
    if study:
        if key!='s1_final_v3' or a2_probe or terminal_heading or not video:raise ValueError('Study requires S1 passage + video')
        run_id='nav_'+study+(f'_attempt{attempt}' if attempt>1 else '')
    dest=ROOT/'outputs/v3_reproduction'/run_id
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        if not execute:dest=Path(tmp)
        else:dest.mkdir(exist_ok=False)
        cmd,files=prepare(cfg,dest)
        if job:configure(job,files)
        if archived:
            from recovery_launcher import VALUES,FLAGS
            for key_arg in VALUES:
                flag='--'+key_arg.replace('_','-')
                if flag in cmd:
                    arg=cmd[cmd.index(flag)+1]
                    expected=archived[key_arg]
                    assert arg==str(expected) or float(arg)==expected,key_arg
            for key_arg in FLAGS:
                assert ('--'+key_arg.replace('_','-') in cmd)==bool(archived[key_arg]),key_arg
        if host:rebind_bank(cmd,files,dest,host)
        for k,filename in [('standing_protocol','protocol.json'),('scene_config','scene.json')]:
            original=obj(src/filename)
            if job and obj(files[k])!=original:raise ValueError('Changed builder '+filename)
            if not job:files[k].write_bytes((src/filename).read_bytes())
        if video or a2_probe:
            protocol=obj(files['standing_protocol'])
            if video:
                protocol['record_native_replay_20hz']=True
            if a2_probe:
                protocol.pop('recovery_stationary_map_v1',None)
                protocol.update(r2m_execution_mode='A2-Autonomous',core_role='probe',
                                core_rgbd_approach=True,core_dock_stand_off_m=.405,
                                engineering_visual_approach_v3=True,
                                core_visible_plane_adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1',
                                a2_observation_standoff_revision='CAMERA_HORIZONTAL_FOV_MARGIN_V1',
                                recovery_sensor_mount_v1=True)
                cmd[cmd.index('--cloth-stand-off-m')+1]='0.95'
                if not passage:
                    protocol['isolated_stationary_contact']=False
                    from recovery_prepare import visual_dr
                    protocol.setdefault('r2m_final_dr',{}).update(visual_dr())
                    cmd.extend(['--standing-test','dock'])
                    cmd[cmd.index('--ordinary-test')+1]='workflow'
                    cmd[cmd.index('--episode-s')+1]='160'
            if terminal_heading:
                protocol['navigation_terminal_heading_v1']=True
            if study:
                from v3_passage import REV
                distance_m=5. if study in ('empty5','s1_5') else 3.
                protocol.update(distance_study_v1=True,passage_odometry=REV,goal_behind_visible_plane_m=distance_m,
                                navigation_terminal_heading_v1=True,heading_rate_cap_rad_s=.30)
                if study.endswith('_visual'):
                    protocol['navigation_static_planes_v1']=True
                if study.startswith('empty'):
                    files['scene_config'].write_bytes((locate('empty').parent/'scene.json').read_bytes())
                    # Fixed before the trial from the original legal S1 frontal depth fit, in odometry coordinates.
                    m=obj(ROOT/'outputs/v3_reproduction/s1_final_v3_attempt2/native/core_navigation_map.json')['map']
                    protocol['empty_task_plane']={k:m[k] for k in ('point','normal','tangent','allowance_m','source_step')}
            files['standing_protocol'].write_text(json.dumps(protocol,indent=2))
        if passage or a2_probe:
            camera_source=(src/'camera.json' if passage else ROOT/'outputs/v3_reproduction/s1_final_v3/camera.json')
            camera=obj(camera_source)
            for k in ['grounding_dino_local_path','sam_local_path']:camera[k]=str((ROOT/camera[k]).resolve())
            overlay=ROOT/'external_inputs/vision_python_overlay_v1'
            if sys.platform.startswith('linux') and overlay.is_dir():
                camera['python_overlay_path']=str(overlay)
            if a2_probe or study:
                camera['vision_device']='cuda:0'
            if a2_probe and not passage:
                files['rgbd_config']=dest/'camera.json'
                cmd.extend(['--rgbd-config',str(files['rgbd_config'])])
            files['rgbd_config'].write_text(json.dumps(camera,indent=2))
        print('validated input',key,cmd)
        if execute:
            os.environ['PYTHONPATH']=os.pathsep.join((str(ROOT),str(HERE),os.getenv('PYTHONPATH','')))
            subprocess.run(cmd,check=True)

if __name__=='__main__':
    os.chdir(ROOT)
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['unpack','verify','physics','checkpoints','case'])
    p.add_argument('names',nargs='*')
    p.add_argument('--host',type=Path)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--video',action='store_true')
    p.add_argument('--a2-probe',action='store_true')
    p.add_argument('--attempt',type=int,default=1)
    p.add_argument('--terminal-heading',action='store_true')
    p.add_argument('--study',choices=['empty3','empty5','s1_3','s1_5','empty3_visual','s1_3_visual'])
    a=p.parse_args()
    if a.mode=='unpack':unpack(a.names or ['runtime','histories'])
    elif a.mode=='checkpoints':check_models()
    elif a.mode=='case':
        if len(a.names)!=1:raise ValueError('One case name is required')
        if a.attempt<1:p.error('--attempt must be positive')
        single(a.names[0],a.host,a.execute,a.video,a.a2_probe,a.attempt,a.terminal_heading,a.study)
    else:verify(a.mode=='physics')

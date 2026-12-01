"""Append-only small nudge/width curriculum; no Kit starts on import."""
from pathlib import Path
import copy,hashlib,json,argparse
from run_sim5090_v1 import ROOT,write,read
from run_sim5090_ordinary_skills_queue import OUT,register

def make_job(tag,side,width=1.4,length='knee',control=True,empty=False,nudge=True,seed=7362):
    prefix='ordinary_'+tag
    asset=copy.deepcopy(read(OUT/'ordinary_knee_curtain_v34.json') if length=='knee' else read(ROOT/'research/round4070_comprehensive_traversability/bimanual_v1_assets/scene_specs/BI_A01_BASIC_CLOTH.json'))
    spec=asset['scene_config'];g=spec['geometry'];g['width_m']=width;g['columns']=round(width/.05)+1
    spec['diagnostic_width_nudge_v40']=True
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    asset['physical_config_id']=spec['physical_config_id']=digest
    asset['width_skill_provenance']=dict(width_m=width,construction_only=True,area_m2=width*g['height_m'],mass_kg=width*g['height_m']*.5,areal_density_kg_m2=.5,free_sides_bottom=True)
    assetpath=OUT/(prefix+'_scene.json');protocolpath=OUT/(prefix+'_protocol.json')
    for f in (assetpath,protocolpath):
        if f.exists():raise FileExistsError(f)
    write(assetpath,asset)
    p=read(OUT/'ordinary_v37_knee_right_s7362_protocol.json')
    p.update(schema='SIM5090_MIRRORED_SINGLE_HAND_NUDGE_V40',single_hand_nudge_v40=True,passage_side=side,nudge_enabled=nudge,nudge_controlled_start=control,controlled_side_initialization=False,controlled_candidate_y_m=(-1 if side=='right'else 1)*.10,candidate_fraction=.5,nudge_forward_m=.10,nudge_lateral_m=.10,nudge_stand_off_m=.46,max_visual_frames=1600,owner_authorization='2026-12-01 attachment4b7644ee; heavy ordinary nudge+width; original ONNX and physics guards retained; no traversability model')
    write(protocolpath,p)
    j=copy.deepcopy(read(OUT/'ordinary_feedback_request_v34.json')['jobs'][1])
    j.update(id=prefix,standing_protocol=str(protocolpath),scene_config=str(assetpath),side=side,foundation_contact='empty'if empty else'normal',cloth_stand_off_m=.46 if control else 1.1,episode_s=65. if empty else 110.,controlled_initialization=control,requires_acceptance=[],seed=seed)
    return j

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--first',action='store_true');args=parser.parse_args()
    if not args.first:raise ValueError('Explicit curriculum stage required')
    jobs=[make_job('v40_empty_'+s+'_s7362',s,empty=True)for s in ('right','left')]
    jobs += [make_job('v40_knee_control_right_'+('nudge'if enabled else'direct')+'_s7362','right',nudge=enabled)for enabled in (False,True)]
    jobs[-1]['requires_acceptance']=[dict(id=jobs[0]['id'],field='nudge')]
    request=OUT/'ordinary_nudge_request_v40.json';write(request,dict(jobs=jobs))
    print(register(jobs,'Owner single-hand nudge: true1.40m mesh+walls at500g/m2. Empty mirrors then controlled knee paired direct/nudge; raw200Hz guard diagnostics; original actor+IK, no PPO.',rolling=True)['manifest_path'])

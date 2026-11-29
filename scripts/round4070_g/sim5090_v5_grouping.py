"""Outcome-blind effective physics identity, including alias/mirror families."""
import copy
import hashlib
import json
from run_sim5090_v1 import ROOT,read,sha,write


def digest(value):
    def numbers(v):
        if isinstance(v,dict):return {k:numbers(x) for k,x in v.items()}
        if isinstance(v,list):return [numbers(x) for x in v]
        if isinstance(v,(int,float)) and not isinstance(v,bool):return 0. if v==0 else float(v)
        return v
    return hashlib.sha256(json.dumps(numbers(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def identity(asset):
    s=asset['scene_config'];geometry=copy.deepcopy(s['geometry']);kind=geometry.get('kind')
    # Names, physical_config_id, seeds and unused cloth properties in an empty
    # or fixed-board scene cannot manufacture an independent configuration.
    active=dict(geometry=geometry)
    if kind not in ('empty','rigid_board'):
        active.update(physics=s.get('physics'),topology=s.get('topology'),sheets=s.get('sheets',[]))
    if s.get('wall') is not None:active['wall']=s['wall']
    if s.get('door') is not None:active['door']=s['door']
    physical=digest(active)
    outer=copy.deepcopy(active);outer.pop('wall',None);outer.pop('door',None)
    # Sagittal mirror pairs stay in the same family. Canonicalize the explicit
    # named topology plus fixed grid indices, rather than using a Scene ID.
    mirror=copy.deepcopy(outer)
    def reflect_topology(t,columns):
        if not t:return t
        if isinstance(t,str):return t.replace('LEFT','@SIDE@').replace('RIGHT','LEFT').replace('@SIDE@','RIGHT')
        if 'kind' in t:t['kind']=t['kind'].replace('LEFT','@SIDE@').replace('RIGHT','LEFT').replace('@SIDE@','RIGHT')
        if t.get('local_fixed_vertex_indices'):
            t['local_fixed_vertex_indices']=sorted((v//columns)*columns+columns-1-v%columns for v in t['local_fixed_vertex_indices'])
        return t
    mirror['geometry']['center_y_m']=-float(mirror['geometry'].get('center_y_m',0.))
    reflect_topology(mirror.get('topology'),int(geometry.get('columns',25)))
    for sheet in mirror.get('sheets',[]):
        if 'center_y_m' in sheet:sheet['center_y_m']=-sheet['center_y_m']
        if 'topology' in sheet:sheet['topology']=reflect_topology(sheet['topology'],int(sheet.get('columns',geometry.get('columns',25))))
    family=min(digest(outer),digest(mirror))
    bucket=int(family[:8],16)%100
    role='train' if kind=='empty' or bucket<60 else 'validation' if bucket<70 else 'calibration' if bucket<85 else 'test'
    return dict(group=physical,matched_family=family,split=role,
        confirmation='Reserved genuinely new physical draws, not these previously registered configurations')


def register(manifest,out):
    path=out/'physical_group_registration_v2.json'
    if path.exists():return read(path)
    entries={}
    for task in manifest['tasks']:
        key=task['physical_config_id']
        if key in entries:continue
        asset=read(ROOT/task['config_path'])
        entries[key]=dict(identity(asset),source_config_sha256=sha(ROOT/task['config_path']),
            parent_split=task['frozen_split'],parent_family=task['matched_family_id'])
    registration=dict(schema='SIM5090_V5_EFFECTIVE_GROUP_AND_FAMILY_SPLIT_V2',entries=entries,
        algorithm_sha256=sha(__file__),outcome_labels_used=False,
        supersedes='V1 broad draw-wide family and alias-specific hash; no formal V5 fit has been frozen',
        original_config_bytes_and_old_split_files_unchanged=True,
        role_rule='Family SHA256 bucket: Train 60%, Validation 10%, Calibration 15%, Test 15%; empty control Train. No label balancing or outcome-dependent reassignment.')
    write(path,registration);return registration

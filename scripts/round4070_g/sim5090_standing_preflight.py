"""CPU startup checks shared by the real CLI and the independent runner."""
import importlib
from pathlib import Path
import numpy as np
from run_sim5090_v1 import ROOT,read,sha
from lift_curtain.control.falcon_contract import JOINT_POS_LOWER,JOINT_POS_UPPER


def validate_standing_arguments(args):
    if args.mode!='eval' or args.checkpoint is not None:
        raise ValueError('STANDING_REQUIRES_ORIGINAL_FALCON_EVAL_NO_CHECKPOINT')
    for name in ('standing_protocol','foundation_bank','foundation_criteria','initial_pose'):
        path=getattr(args,name,None)
        if path is None or str(path) in ('None','null','') or not Path(path).is_file():
            raise ValueError('MISSING_STANDING_INPUT:'+name)
    protocol=read(args.standing_protocol);bank=read(args.foundation_bank);initial=read(args.initial_pose)
    for name in ('initial_upper_reference','extended_upper_reference'):
        value=np.asarray(protocol[name]);
        if value.shape!=(14,) or not np.isfinite(value).all() or np.any(value<JOINT_POS_LOWER[15:]) or np.any(value>JOINT_POS_UPPER[15:]):
            raise ValueError('INVALID_STANDING_REFERENCE:'+name)
    if initial['schema']!='SIM5090_RECORDED_STANDING_INITIALIZATION_V1':raise ValueError('BAD_INITIAL_SCHEMA')
    for path,digest in initial['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('INITIAL_SOURCE_HASH_MISMATCH:'+path)
    for name,width in [('q',29),('qdot',29),('q_cmd',29),('root_state',13),('upper_reference',14)]:
        a=np.asarray(initial[name]);
        if a.shape!=(width,) or not np.isfinite(a).all():raise ValueError('BAD_INITIAL_STATE:'+name)
    if sha(bank['urdf'])!=bank['urdf_sha256']:raise ValueError('URDF_HASH_MISMATCH')
    for module in ('sim5090_standing_probe','sim5090_standing_surface','sim5090_falcon_foundation_contact','physics_scene_builder','bimanual_dynamic_scene_builder'):
        importlib.import_module(module)
    if protocol.get('encoder_cartesian_retract'):importlib.import_module('sim5090_standing_retract')
    if 'fixed_tip_offsets_m' in protocol:
        offsets=np.asarray(protocol['fixed_tip_offsets_m'])
        if offsets.shape!=(2,3) or not np.isfinite(offsets).all():raise ValueError('INVALID_FIXED_TIPS')
    for key,lo,hi in [('probe_extension_s',4.,20.),('probe_retract_s',4.,20.),('approach_speed_mps',.08,.22),('simulation_safety_depth_ceiling_m',.08,.10)]:
        if key in protocol and not lo<=float(protocol[key])<=hi:raise ValueError('INVALID_PROTOCOL_BOUND:'+key)
    kind=args.foundation_contact
    if kind!='empty':
        if args.scene_config is None or not args.scene_config.is_file():raise ValueError('CONTACT_SCENE_REQUIRED')
        asset=read(args.scene_config)
        if asset['scene_id']!=asset['scene_config']['scene_id']:raise ValueError('SCENE_ID_MISMATCH')
        from sim5090_falcon_foundation_contact import contact_asset
        if asset['scene_id'] not in ('BI_C_LEFT_EDGE_FIXED','BI_C_RIGHT_EDGE_FIXED'):contact_asset(asset,kind,.72)
    if protocol.get('isolated_stationary_contact'):
        from sim5090_standing_surface import controlled_initial_clearance
        controlled_initial_clearance(initial,args.cloth_stand_off_m,.72,.70 if kind=='rigid' else None)
    if args.standing_test=='dock' or (args.standing_test=='contact' and not protocol.get('isolated_stationary_contact')):
        c=read(args.rgbd_config)
        for key in ('grounding_dino_local_path','sam_local_path'):
            if not Path(c[key]).exists():raise ValueError('VISION_MODEL_MISSING:'+key)
    return True

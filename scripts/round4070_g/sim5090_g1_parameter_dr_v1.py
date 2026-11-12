"""Apply finite physical parameters to existing Builders with unchanged control."""
import argparse
import faulthandler
from pathlib import Path
import shutil
import sys

import bimanual_dynamic_scene_builder as builder
import sim5090_g1_paired_fatal_trace_v2 as entry
from sim5090_parameter_profiles_v1 import PROFILES
from run_sim5090_v1 import sha, write

BUILD = builder.BimanualSceneComposer.build_native
PROFILE = None


def build_native(self, stage, asset, prim_root='/World/Bimanual'):
    profile,scene = PROFILES[PROFILE],asset['scene_config']
    if scene['scene_id']!=profile['scene_id']:
        raise ValueError('DR source scene mismatch')
    scene['physics'].update(profile['physics'])
    scene['physical_config_id'] += '_SIM5090_PARAMETER_DR_V1_'+PROFILE.upper()
    asset['sim5090_dr'] = dict(id='SIM5090_PARAMETER_DR_V1',profile=PROFILE,
        changed_physical_parameters=profile['physics'],source_asset_unchanged=True)
    return BUILD(self,stage,asset,prim_root=prim_root)


def run(args):
    root = Path(args.run_root)
    for source in (Path(__file__),Path(__file__).with_name('sim5090_parameter_profiles_v1.py')):
        shutil.copyfile(source,root/'source_snapshot'/source.name)
    write(root/'parameter_dr_v1.json',dict(id='SIM5090_PARAMETER_DR_V1',profile=PROFILE,
        physical_parameters=PROFILES[PROFILE],source_sha256=sha(__file__),
        profiles_sha256=sha(Path(__file__).with_name('sim5090_parameter_profiles_v1.py')),
        builder_sha256=sha(builder.__file__),
        frozen_controller_observation_limits_changed=False,
        outcome='Unknown until both actual actions and independent physics audits complete'))
    return entry.run(args)


if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--parameter-profile',required=True,choices=tuple(PROFILES))
    selected,remaining = parser.parse_known_args()
    PROFILE = selected.parameter_profile
    sys.argv = [sys.argv[0]]+remaining
    builder.BimanualSceneComposer.build_native = build_native
    faulthandler.dump_traceback_later = entry.fatal_trace_only
    entry.paired.worker.run = run
    entry.paired.followup.execute = entry.guarded_paired_execute
    raise SystemExit(entry.paired.worker.main())

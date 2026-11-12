"""New physical fixtures with the existing frozen shared probe and branch actions."""
import argparse
import faulthandler
from pathlib import Path
import shutil
import sys

import bimanual_dynamic_scene_builder as builder
import sim5090_g1_lateral_wall_v3 as lateral
import sim5090_g1_paired_fatal_trace_v2 as entry
from sim5090_recovery_profiles_v1 import PROFILES
from run_sim5090_v1 import sha,write

BUILD = builder.BimanualSceneComposer.build_native
PROFILE = None


def build_native(self,stage,asset,prim_root='/World/Bimanual'):
    profile = PROFILES[PROFILE]
    scene = asset['scene_config']
    if scene['scene_id']!=profile['scene_id']:
        raise ValueError('Recovery fixture source scene mismatch')
    scene['physics'].update(profile['physics'])
    scene['physical_config_id'] += '_RECOVERY_V1_'+PROFILE.upper()
    if profile['kind']=='lateral':
        return lateral.build_native(self,stage,asset,prim_root=prim_root)
    return BUILD(self,stage,asset,prim_root=prim_root)


def run(args):
    root = Path(args.run_root)
    for source in (Path(__file__),Path(__file__).with_name('sim5090_recovery_profiles_v1.py')):
        shutil.copyfile(source,root/'source_snapshot'/source.name)
    write(root/'recovery_fixture_v1.json',dict(id='SIM5090_RECOVERY_FIXTURE_V1',profile=PROFILE,
        fixture=PROFILES[PROFILE],source_sha256=sha(__file__),
        profiles_sha256=sha(Path(__file__).with_name('sim5090_recovery_profiles_v1.py')),
        builder_sha256=sha(builder.__file__),frozen_controller_changed=False,
        labels='Unknown until actual frozen candidate actions and independent audits'))
    if PROFILES[PROFILE]['kind']=='lateral':
        lateral.SIDE = PROFILES[PROFILE]['side']
        return lateral.run(args)
    return entry.run(args)


if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--recovery-profile',required=True,choices=tuple(PROFILES))
    selected,remaining = parser.parse_known_args()
    PROFILE = selected.recovery_profile
    sys.argv = [sys.argv[0]]+remaining
    builder.BimanualSceneComposer.build_native = build_native
    faulthandler.dump_traceback_later = entry.fatal_trace_only
    entry.paired.worker.run = run
    entry.paired.followup.execute = entry.guarded_paired_execute
    raise SystemExit(entry.paired.worker.main())

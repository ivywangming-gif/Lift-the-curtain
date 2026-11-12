"""Finite-width A02 rigid geometry; unchanged shared probe and legal followups."""
import argparse
import faulthandler
from pathlib import Path
import shutil
import sys

import bimanual_dynamic_scene_builder as builder
import sim5090_g1_lateral_wall_v3 as lateral
import sim5090_g1_paired_fatal_trace_v2 as entry
from sim5090_rigid_recovery_profiles_v1 import PROFILES
from run_sim5090_v1 import sha,write

BUILD = builder.BimanualSceneComposer.build_native
PROFILE = None


def build_native(self,stage,asset,prim_root='/World/Bimanual'):
    p,scene = PROFILES[PROFILE],asset['scene_config']
    if scene['scene_id']!='BI_A02_RIGID_BOARD' or scene['geometry']['kind']!='rigid_board':
        raise ValueError('Finite rigid adapter only supports the existing A02 static rigid control')
    center_y = (1 if p['side']=='left' else -1)*(p['inner_edge_abs_y_m']+p['width_m']/2)
    scene['geometry'].update(width_m=p['width_m'],center_y_m=center_y)
    # The existing native rigid Builder accepts zero gap for a bare rigid board.
    # No deformable surface is introduced and no historical asset is modified.
    scene['wall'] = dict(initial_gap_m=0.,width_m=p['width_m'],height_m=p['height_m'],
        thickness_m=p['thickness_m'],center_y_m=center_y,bottom_z_m=0.,fixed=True)
    scene['physical_config_id'] += '_FINITE_RIGID_RECOVERY_V1_'+PROFILE.upper()
    return BUILD(self,stage,asset,prim_root=prim_root)


def run(args):
    root = Path(args.run_root)
    for source in (Path(__file__),Path(__file__).with_name('sim5090_rigid_recovery_profiles_v1.py')):
        shutil.copyfile(source,root/'source_snapshot'/source.name)
    fixture = dict(id='SIM5090_FINITE_RIGID_RECOVERY_V1',profile=PROFILE,fixture=PROFILES[PROFILE],
        source_sha256=sha(__file__),profiles_sha256=sha(Path(__file__).with_name('sim5090_rigid_recovery_profiles_v1.py')),
        builder_sha256=sha(builder.__file__),frozen_controller_changed=False,
        labels='Unknown until both actual actions and independent native geometry audits complete',
        scope='New A02 bare finite rigid geometry. Reuses V3 finite corridor certificate, not '
            'a claim that the original B-family-only lateral builder created this A02 asset.')
    write(root/'recovery_fixture_v1.json',fixture)
    write(root/'recovery_rigid_v1.json',fixture)
    lateral.SIDE = PROFILES[PROFILE]['side']
    return lateral.run(args)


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

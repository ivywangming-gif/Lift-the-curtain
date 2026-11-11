"""Mirror finite-width hidden walls using the unchanged Builder and probe/action."""
import argparse
import copy
import faulthandler
from pathlib import Path
import shutil
import sys

import bimanual_dynamic_scene_builder as builder
import sim5090_g1_paired_fatal_trace_v2 as entry
from run_sim5090_v1 import sha, write

BUILD = builder.BimanualSceneComposer.build_native
SIDE = None
EDGE, WIDTH = .08, .60


def build_native(self, stage, asset, prim_root='/World/Bimanual'):
    scene = asset['scene_config']
    if scene['scene_id'] not in tuple('BI_B_WALL_'+gap+'CM' for gap in ('02','04','06','08')):
        raise ValueError('Lateral DR only supports the existing four hidden-wall assets')
    wall = scene['wall']
    if not wall['fixed']:
        raise ValueError('Lateral DR requires a fixed native wall')
    wall['width_m'] = WIDTH
    wall['center_y_m'] = (1 if SIDE=='left' else -1)*(EDGE+WIDTH/2)
    scene['physical_config_id'] += '_LATERAL_WALL_'+SIDE.upper()+'_V3'
    asset['sim5090_dr'] = dict(id='SIM5090_LATERAL_WALL_V3',side=SIDE,
        wall_width_m=WIDTH,inner_edge_abs_y_m=EDGE,
        source_asset_unchanged=True,controller_probe_observation_unchanged=True)
    return BUILD(self, stage, asset, prim_root=prim_root)


def run(args):
    root = Path(args.run_root)
    shutil.copyfile(__file__,root/'source_snapshot'/Path(__file__).name)
    write(root/'lateral_wall_dr_v3.json',dict(id='SIM5090_LATERAL_WALL_V3',side=SIDE,
        inner_edge_abs_y_m=EDGE,width_m=WIDTH,
        center_y_m=(1 if SIDE=='left' else -1)*(EDGE+WIDTH/2),
        source_sha256=sha(__file__),builder_sha256=sha(builder.__file__),
        frozen_probe_and_followup_changed=False,
        candidate_centers_y_m=dict(left=.18,right=-.18),
        negative_certificate_corridors_y_m=dict(left=[.10,.35],right=[-.35,-.10]),
        negative_certificate_alignment_seconds=3.,
        scope='Actual bounded candidate actions, not all possible navigation paths. '
            'No material name or wall metadata enters the deployed observation tensor.'))
    return entry.run(args)


if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--wall-lateral-side',required=True,choices=('left','right'))
    selected, remaining = parser.parse_known_args()
    SIDE = selected.wall_lateral_side
    sys.argv = [sys.argv[0]]+remaining
    builder.BimanualSceneComposer.build_native = build_native
    faulthandler.dump_traceback_later = entry.fatal_trace_only
    entry.paired.worker.run = run
    entry.paired.followup.execute = entry.guarded_paired_execute
    raise SystemExit(entry.paired.worker.main())

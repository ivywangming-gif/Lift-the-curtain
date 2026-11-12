"""Versioned closer A02 geometry using the unchanged V1 native authoring function."""
import argparse
import faulthandler
from pathlib import Path
import shutil
import sys

import sim5090_g1_rigid_recovery_v1 as previous
from sim5090_rigid_recovery_profiles_v2 import PROFILES
from run_sim5090_v1 import sha,write

PROFILE = None


def run(args):
    root = Path(args.run_root)
    sources = [Path(__file__),Path(__file__).with_name('sim5090_rigid_recovery_profiles_v2.py'),
        Path(previous.__file__)]
    for source in sources:
        shutil.copyfile(source,root/'source_snapshot'/source.name)
    fixture = dict(id='SIM5090_FINITE_RIGID_RECOVERY_V2',profile=PROFILE,fixture=PROFILES[PROFILE],
        source_sha256=sha(__file__),profiles_sha256=sha(sources[1]),
        native_authoring_source_sha256=sha(previous.__file__),
        builder_sha256=sha(previous.builder.__file__),frozen_controller_changed=False,
        labels='Unknown until both actual actions and independent native geometry audits complete',
        scope='Closer A02 geometry after far fixtures produced identical probe histories. '
            'Initial collision, actual contact, STOP/retract and outcome still require real checks. '
            'No probe, FALCON, common observation or physical acceptance change.')
    write(root/'recovery_fixture_v1.json',fixture)
    write(root/'recovery_rigid_v1.json',fixture)
    previous.lateral.SIDE = PROFILES[PROFILE]['side']
    return previous.lateral.run(args)


if __name__=='__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--recovery-profile',required=True,choices=tuple(PROFILES))
    selected,remaining = parser.parse_known_args()
    PROFILE = selected.recovery_profile
    previous.PROFILES,previous.PROFILE = PROFILES,PROFILE
    sys.argv = [sys.argv[0]]+remaining
    previous.builder.BimanualSceneComposer.build_native = previous.build_native
    faulthandler.dump_traceback_later = previous.entry.fatal_trace_only
    previous.entry.paired.worker.run = run
    previous.entry.paired.followup.execute = previous.entry.guarded_paired_execute
    raise SystemExit(previous.entry.paired.worker.main())

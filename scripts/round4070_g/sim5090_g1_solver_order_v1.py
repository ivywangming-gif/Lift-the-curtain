"""Test the supported PhysX solver order while preserving frozen robot actions."""
import argparse
import faulthandler
from pathlib import Path
import shutil
import sys

import sim5090_g1_recovery_v1 as recovery
from run_sim5090_v1 import sha, write

PROFILE = None
RUN_ROOT = None
SIMULATION_CFG = None
ID = 'SIM5090_ARTICULATION_CONTACT_LAST_V1'
FROZEN = {
    'sim5090_g1_safety.py': 'c1b3c4359abc667a7f849ea441d07cc29fccf83d786b704790ca765126c9613a',
    'sim5090_followup.py': '6ff196b3e1f5fd721938399df77e0614e295bafc105e56dce984d6c1a15c4e63',
    'sim5090_g1_paired.py': 'acdd7e8c5e9f043661517ad40603eb0ff4a39de54d26a0c9ad98a5cce5910fc2',
}


def simulation_cfg(*args, **kwargs):
    cfg = SIMULATION_CFG(*args, **kwargs)
    if not hasattr(cfg.physx, 'solve_articulation_contact_last'):
        raise RuntimeError('Installed Isaac Lab does not expose the supported solver order')
    cfg.physx.solve_articulation_contact_last = True
    return cfg


def build_native(self, stage, asset, prim_root='/World/Bimanual'):
    prim = stage.GetPrimAtPath('/World/PhysicsScene')
    actual = prim.GetAttribute('physxScene:solveArticulationContactLast').Get()
    if actual is not True:
        raise RuntimeError('Native PhysX scene did not retain the requested solver order')
    write(RUN_ROOT/'solver_order_variant_v1.json', dict(
        id=ID, profile=PROFILE, source_sha256=sha(__file__),
        frozen_source_sha256=FROZEN,
        physics_scene_path=str(prim.GetPath()),
        attribute='physxScene:solveArticulationContactLast', actual_value=actual,
        physics_dt_s=.005, controller_hz=50, robot_position_iterations=8,
        robot_velocity_iterations=4, joint_limits_changed=False,
        frozen_probe_and_followup_changed=False,
        physical_configuration_group_policy='Same geometry/material remains the same physical group; '
            'solver order is a recorded numerical variant, never a new physical configuration.',
        reason='Test contact-induced right ankle velocity spikes with maximum joint velocity '
            'enforced last. Old failed runs remain invalid. Every new branch requires unchanged audits.'))
    return recovery.build_native(self, stage, asset, prim_root=prim_root)


def run(args):
    global RUN_ROOT, SIMULATION_CFG
    import isaaclab.sim as sim_utils
    RUN_ROOT = Path(args.run_root)
    for name, digest in FROZEN.items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise RuntimeError('Frozen source changed: '+name)
    shutil.copyfile(__file__, RUN_ROOT/'source_snapshot'/Path(__file__).name)
    recovery.PROFILE = PROFILE
    SIMULATION_CFG = sim_utils.SimulationCfg
    sim_utils.SimulationCfg = simulation_cfg
    try:
        return recovery.run(args)
    finally:
        sim_utils.SimulationCfg = SIMULATION_CFG


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--recovery-profile', required=True, choices=tuple(recovery.PROFILES))
    selected, remaining = parser.parse_known_args()
    PROFILE = selected.recovery_profile
    sys.argv = [sys.argv[0]]+remaining
    recovery.builder.BimanualSceneComposer.build_native = build_native
    faulthandler.dump_traceback_later = recovery.entry.fatal_trace_only
    recovery.entry.paired.worker.run = run
    recovery.entry.paired.followup.execute = recovery.entry.guarded_paired_execute
    raise SystemExit(recovery.entry.paired.worker.main())

"""Reuse the exact paired physics/controller with fatal-only Python diagnostics.

Periodic stack dumping coincided with native process deaths at 60-second
boundaries. This isolated diagnostic variant tests that hypothesis without
changing the physics, controller, observation window, or outcome auditor.
"""
import faulthandler
from pathlib import Path
import shutil

import sim5090_g1_paired as paired
from sim5090_pre_followup_gate import guarded_execute
from run_sim5090_v1 import sha, write


def fatal_trace_only(timeout, repeat=False, file=None, exit=False):
    if exit:
        raise ValueError('Fatal trace variant cannot replace an exit watchdog')
    faulthandler.enable(file=file, all_threads=True)


def run(args):
    root = Path(args.run_root)
    shutil.copyfile(__file__, root/'source_snapshot'/Path(__file__).name)
    write(root/'diagnostic_trace_variant_v2.json', dict(
        id='SIM5090_PAIRED_FATAL_TRACE_ONLY_V2',
        source_sha256=sha(__file__),
        paired_worker_sha256=sha(paired.__file__),
        safety_worker_sha256=sha(paired.worker.__file__),
        periodic_python_stack_dump_enabled=False,
        fatal_signal_stack_dump_enabled=True,
        dynamics_controller_and_safety_limits_changed=False,
        rationale='Test periodic stack-dump hypothesis; prior SIGSEGV at approximately '
            '61.4 and 121.4 seconds. This is not yet a proven crash root cause.'))
    return paired.run(args)


def guarded_paired_execute(*args,**kwargs):
    return guarded_execute(paired.paired_execute,*args,**kwargs)


if __name__ == '__main__':
    faulthandler.dump_traceback_later = fatal_trace_only
    paired.worker.run = run
    paired.followup.execute = guarded_paired_execute
    raise SystemExit(paired.worker.main())

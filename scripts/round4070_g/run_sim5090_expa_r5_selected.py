"""Resume R5 with the registered engineering primary only.

The engineering selection is deliberately separate from final independent
confirmation.  This entrypoint never opens a second model architecture.
"""
import argparse
import os
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/round4070_g"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--render-first", action="store_true")
    ap.add_argument("--dr-check-first", action="store_true")
    args = ap.parse_args()
    selection_path = Path(args.selection).resolve()
    from run_sim5090_expa_r5 import read, D, state, heartbeat
    from run_sim5090_expa_r5 import queue
    if os.environ.get('R2M_NATIVE_RUNTIME_INITIALIZED') != '1':
        environment = queue.runtime_environment()
        environment['R2M_NATIVE_RUNTIME_INITIALIZED'] = '1'
        os.execve(sys.executable, [sys.executable, '-u', str(Path(__file__).resolve()), *sys.argv[1:]], environment)
    from pxr import Usd
    selection = read(selection_path)
    if selection.get("method") != "R2-M":
        raise SystemExit("SELECTED_ENTRYPOINT_REQUIRES_R2-M")
    selection.setdefault("input_architecture_and_protocol_frozen", True)
    # Exercise the same interpreter/import path used by both the coordinator
    # and its children. A shell-only PYTHONPATH repair is insufficient.
    import lift_curtain.control.falcon_contract
    from sim5090_r2m_evidence import repair_cached_errors
    repair_cached_errors()
    if args.audit_only:
        return
    threading.Thread(target=heartbeat, daemon=True).start()
    if args.render_first:
        import fcntl
        from run_sim5090_expa_r5 import V
        from video_sim5090_r2m_final import representative
        with (V/'coordinator.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for _ in range(3):
                representative()
    state("SELECTED_MODEL_SCALING_STARTING", method="R2-M", selection=str(selection_path),
          test_confirmation_used=False)
    from sim5090_r2m_final import run, state as final_state
    try:
        run(selection,dr_check_first=args.dr_check_first)
    except Exception as exc:
        if str(exc)=='PAUSED_AT_JOB_BOUNDARY':
            final_state('WAITING_FOR_DATA',reason='Intentional source reload at completed physical-job boundary; no worker interrupted')
            return
        final_state('TECHNICALLY_BLOCKED',error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == "__main__":
    main()

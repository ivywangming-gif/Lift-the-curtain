"""Resume R5 with the registered engineering primary only.

The engineering selection is deliberately separate from final independent
confirmation.  This entrypoint never opens a second model architecture.
"""
import argparse
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/round4070_g"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    args = ap.parse_args()
    selection_path = Path(args.selection).resolve()
    from run_sim5090_expa_r5 import read, D, state, heartbeat
    from sim5090_expa_r5_scaling import continue_selected
    selection = read(selection_path)
    if selection.get("method") != "R2-M":
        raise SystemExit("SELECTED_ENTRYPOINT_REQUIRES_R2-M")
    selection.setdefault("input_architecture_and_protocol_frozen", True)
    threading.Thread(target=heartbeat, daemon=True).start()
    state("SELECTED_MODEL_SCALING_STARTING", method="R2-M", selection=str(selection_path),
          test_confirmation_used=False)
    continue_selected(selection, selection_path=selection_path)


if __name__ == "__main__":
    main()

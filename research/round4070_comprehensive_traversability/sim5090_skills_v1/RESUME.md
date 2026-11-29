# FALCON skill phase recovery

Working directory: `/home/ivy/curtein/round4070-g-5090`.

```bash
systemctl --user status sim5090-falcon-skills.service --no-pager -l
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python scripts/round4070_g/run_sim5090_falcon_skill_queue.py --status
tail -f outputs/round4070_comprehensive_traversability/sim5090_skills_v1/independent_queue.log
```

The service runs outside the Codex session. It is finite, has no automatic
restart or trial retry, and does not resume the paused Natural V5 acquisition.
To pause, SIGTERM reaches the queue parent first and it exits at a job boundary:

```bash
systemctl --user stop sim5090-falcon-skills.service
```

To resume after checking the real checkpoint and remaining registered jobs:

```bash
systemctl --user start sim5090-falcon-skills.service
```

Completed jobs are skipped. Existing interrupted job directories are retained
and explicitly recorded as interrupted, never overwritten or replayed silently.
The immutable queue manifest is `skill_queue_v2.json` (V1 preserved); actual jobs, launches,
child PID and remaining queue are in `PROGRESS_CHECKPOINT.json` under the phase
output directory. Every checkpoint records actor, new critic, both optimizers
and random generator state. Native physics restarts from an episode reset;
mid-episode PhysX restoration is not claimed.

The validated short-training source checkpoint is:

`outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ppo_modefix_04/checkpoint_000032.pt`

Example for an explicitly NEW bounded continuation, using the same environment
setup as the registered queue (do not launch while another Kit holds the lock):

```bash
/home/ivy/miniconda3/envs/falcon_isaaclab/bin/python - <<'PY'
import sys, subprocess
sys.path[:0] = ['scripts/round4070_g', '.']
from run_sim5090_v3_queue import runtime_environment
subprocess.run([
    sys.executable, '-u', 'scripts/round4070_g/sim5090_falcon_skills.py',
    '--mode', 'train', '--num-envs', '6', '--height', '.80',
    '--updates', '16', '--rollout', '128', '--perturbation-n', '3',
    '--solver-position-iterations', '32', '--solver-velocity-iterations', '8',
    '--checkpoint', 'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/ppo_modefix_04/checkpoint_000032.pt',
    '--run-root', 'outputs/round4070_comprehensive_traversability/sim5090_skills_v1/manual_continuation_NEW_ID'
], env=runtime_environment(), check=True)
PY
```

This is an example, not an additional registered launch. Account for any new
manual continuation in the phase ledger before running it. No push is required.

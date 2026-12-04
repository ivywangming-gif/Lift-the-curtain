#!/usr/bin/env bash
set -euo pipefail
cd /home/ivy/curtein/round4070-g-5090
if systemctl --user is-active --quiet sim5090-expa-r4.service; then
  systemctl --user status sim5090-expa-r4.service --no-pager
  exit 0
fi
exec systemd-run --user --collect --unit=sim5090-expa-r4 \
  --property=WorkingDirectory=/home/ivy/curtein/round4070-g-5090 \
  --setenv=PYTHONPATH=.:scripts/round4070_g \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u -c \
  'import os,sys; from run_sim5090_core_v4_experiment_a import queue; os.execve(sys.executable,[sys.executable,"-u","scripts/round4070_g/continue_sim5090_expa_r4.py"],queue.runtime_environment())'

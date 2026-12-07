#!/usr/bin/env bash
set -euo pipefail
cd /home/ivy/curtein/round4070-g-5090
for unit in sim5090-r2m-final.service sim5090-r2m-final-v1.service sim5090-r2m-final-v2.service; do
  if systemctl --user is-active --quiet "$unit"; then
    systemctl --user status "$unit" --no-pager
    exit 0
  fi
done
exec systemd-run --user --collect --unit=sim5090-r2m-final \
  --working-directory=/home/ivy/curtein/round4070-g-5090 --property=Type=exec \
  /home/ivy/miniconda3/envs/falcon_isaaclab/bin/python -u \
  /home/ivy/curtein/round4070-g-5090/scripts/round4070_g/run_sim5090_expa_r5_selected.py \
  --selection /home/ivy/curtein/round4070-g-5090/outputs/round4070_comprehensive_traversability/sim5090_core_v1/core_v4/experiment_a/final_r5/ENGINEERING_PRIMARY_SELECTION.json \
  --dr-check-first

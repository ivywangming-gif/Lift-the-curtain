"""Finish the live Kit job, then replace only its waiting orchestration parent.

Never pause or signal Kit/renderer. This handoff consumes the existing budget
and adopts the actual finished queue instead of repeating that episode.
"""
import argparse
from datetime import datetime,timezone
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from run_sim5090_v1 import ROOT,read,write,sha
from run_sim5090_v3_queue import runtime_environment


def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-pid',type=int,required=True);p.add_argument('--queue',required=True)
    a=p.parse_args()
    command=Path('/proc')/str(a.parent_pid)/'cmdline'
    if b'continue_sim5090_coverage_memory_v1.py' not in command.read_bytes():raise ValueError('Not the expected orchestration parent')
    folder=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3/continuations/v4_17_coverage_predictive_memory'
    queue=folder.parent.parent/'queues'/a.queue/'state.json'
    # Only this Python parent is waiting in subprocess.run; Kit has a separate
    # process/session and continues normally. No process-group signals here.
    os.kill(a.parent_pid,signal.SIGSTOP)
    def save(status):
        write(folder/'readback_handoff_v2.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),
            waiting_parent_pid=a.parent_pid,queue=str(queue.relative_to(ROOT)),kit_or_renderer_signaled=False,
            old_raw_preserved=True,extra_launch_budget=0,script_sha256=sha(__file__)))
        print(status,flush=True)
    save('WAITING_FOR_LIVE_KIT_AND_VIDEO_TO_FINISH')
    started=time.monotonic()
    try:
        while read(queue).get('status')!='QUEUE_COMPLETE':
            if time.monotonic()-started>2400:raise RuntimeError('Live queue did not return within handoff window')
            time.sleep(5)
        save('ACTUAL_NATIVE_QUEUE_COMPLETE_PARENT_REPLACEMENT')
        os.kill(a.parent_pid,signal.SIGTERM);os.kill(a.parent_pid,signal.SIGCONT)
        while command.exists():time.sleep(1)
        save('RUNNING_REVISED_ORCHESTRATOR_SAME_BUDGET')
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('continue_sim5090_coverage_memory_v2.py'))],
            cwd=ROOT,env=runtime_environment(),check=True)
    except BaseException:
        if command.exists():os.kill(a.parent_pid,signal.SIGCONT)
        save('HANDOFF_RECOVERY_REQUIRED');raise


if __name__=='__main__':main()

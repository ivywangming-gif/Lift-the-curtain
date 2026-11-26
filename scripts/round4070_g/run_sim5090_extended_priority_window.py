"""Insert actual arms-held outcome checks between controls and scene coverage.

Only the CPU parent waiting for its control runner is stopped. The actual
control runner/Kit child finishes uninterrupted. Resume the parent in finally;
no physical process is paused, rewound, or run concurrently.
"""
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

from run_sim5090_v1 import ROOT, read, write
from run_sim5090_v3_queue import runtime_environment

HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/round4070_comprehensive_traversability/sim5090_v3'
FOLDER=OUT/'continuations/v4_7_arms_held_priority_window'


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    def checkpoint(status,**extra):
        write(FOLDER/'state.json',dict(status=status,time_utc=datetime.now(timezone.utc).isoformat(),
            physical_child_paused=False,research_complete=False,**extra))
        print('ARMS_HELD_WINDOW',status,extra,flush=True)
    def stop(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    state_path=OUT/'continuations/v4_5_runtime_diagnostic_repair/state.json'
    control_path=OUT/'queues/v4_5_no_asyncdump_controls_speed004_ik015/state.json'
    def identity(pid):
        p=Path('/proc')/str(pid)
        args=p.joinpath('cmdline').read_bytes().split(b'\0')
        token=p.joinpath('stat').read_text().rsplit(') ',1)[1].split()[19]
        if not any(Path(os.fsdecode(arg)).name=='continue_sim5090_runtime_repair.py' for arg in args if arg):
            raise ValueError('Unexpected process identity')
        return token
    checkpoint('WAITING_FOR_CONTROL_RUNNER')
    pid=token=None;code=None
    try:
        while pid is None:
            state=read(state_path)
            if state['status']=='GLOBAL_RESOURCE_STOP':checkpoint('GLOBAL_RESOURCE_STOP');return
            if state['status']=='ACTUAL_REPAIRED_CONTROLS':
                for candidate in Path('/proc').glob('[0-9]*/cmdline'):
                    try:
                        selected=int(candidate.parent.name);value=identity(selected)
                        os.kill(selected,signal.SIGSTOP);pid,token=selected,value;break
                    except (OSError,ValueError,ProcessLookupError):continue
            elif state['status'] in ('ACTUAL_REMAINING_SCENES','DIAGNOSTIC_BATCH_FINISHED_SUPERVISION_AND_TRAINING_NOT_COMPLETE'):
                checkpoint('NO_PRIORITY_WINDOW_COVERAGE_ALREADY_RUNNING');return
            if pid is None:time.sleep(5)
        checkpoint('CPU_PARENT_WAIT_PAUSED_CONTROL_PHYSICS_UNINTERRUPTED',pid=pid,start_token=token)
        while True:
            if control_path.exists():
                state=read(control_path)
                if any(row.get('hard_stop')=='GLOBAL_RESOURCE_LIMIT' for row in state.get('completed',[])):
                    checkpoint('GLOBAL_RESOURCE_STOP',pid=pid);return
                if state['status']=='QUEUE_COMPLETE':break
                if state['status'] in ('PINNED_SOURCE_CHANGED','CHECKPOINT_NOT_COMPLETE'):
                    checkpoint('CONTROL_EXECUTOR_RECOVERY_REQUIRED',pid=pid);return
            time.sleep(5)
        command=[sys.executable,'-u',str(HERE/'run_sim5090_extended_followups.py'),
            '--source-queue','v4_2_budget24_representatives','--queue-name','v4_7_arms_held_outcomes',
            '--scenes','BI_C_LEFT_EDGE_FIXED','BI_D_DENSITY_HIGH','--max-new-launches','4']
        checkpoint('RUNNING_ACTUAL_ARMS_HELD_OUTCOMES',pid=pid,start_token=token,command=shlex.join(command))
        with (FOLDER/'actual_arms_held_outcomes.log').open('a') as log:
            code=subprocess.run(command,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT).returncode
    finally:
        if pid is not None:
            try:
                if identity(pid)==token:os.kill(pid,signal.SIGCONT)
            except (OSError,ValueError,ProcessLookupError):pass
            checkpoint('CPU_PARENT_RESUMED',pid=pid,actual_outcome_runner_return_code=code)


if __name__=='__main__':main()

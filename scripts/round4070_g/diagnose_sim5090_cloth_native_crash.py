"""One source-pinned GDB reproduction of the actual ordinary-cloth SIGBUS."""
from pathlib import Path
import json
import os
import shlex
import signal
import subprocess
import sys

from run_sim5090_v1 import ROOT, read, sha, write
from run_sim5090_v3_queue import runtime_environment, capture_natural_video
from continue_sim5090_natural_motion_coverage import source_matches

OUT = ROOT / 'outputs/round4070_comprehensive_traversability/sim5090_v3'
PRIMARY = 'v4_2_budget24_representatives'
QUEUE = 'v4_ordinary_cloth_sigbus_gdb_v1'


def main():
    primary = read(OUT / 'queues' / PRIMARY / 'state.json')
    if primary['status'] != 'QUEUE_COMPLETE' or not source_matches(primary):
        raise ValueError('Finish the pinned primary queue before isolated reproduction')
    original = next(row for row in primary['completed'] if row['run_id'].startswith('BI_A01_BASIC_CLOTH_s'))
    launch = OUT / 'queues' / PRIMARY / 'logs' / (original['run_id'] + '.launch.json')
    raw = OUT / 'raw' / (original['run_id'] + '_gdb_sigbus_v1')
    folder = OUT / 'queues' / QUEUE; folder.mkdir(parents=True, exist_ok=True)
    command = read(launch)['command'].copy()
    command[command.index('--run-root') + 1] = str(raw)
    event = folder / 'inferior_event.json'
    script = folder / 'capture.gdb'
    code = ('set pagination off\nset confirm off\n'
        'handle SIGSEGV stop print nopass\nhandle SIGBUS stop print nopass\n'
        'python\nimport gdb,json\n'
        f'_target = {str(event)!r}\n'
        'def record_stop(e):\n'
        '    if isinstance(e,gdb.SignalEvent):\n'
        '        with open(_target,"w") as f: json.dump(dict(signal=e.stop_signal,inferior_exit_code=None),f)\n'
        'def record_exit(e):\n'
        '    if getattr(e,"exit_code",None) is not None:\n'
        '        with open(_target,"w") as f: json.dump(dict(signal=None,inferior_exit_code=e.exit_code),f)\n'
        'gdb.events.stop.connect(record_stop)\ngdb.events.exited.connect(record_exit)\nend\n'
        'run\nthread apply all bt 12\nquit\n')
    if script.exists() and script.read_text() != code:
        raise ValueError('Debugger program changed')
    if not script.exists():script.write_text(code)
    argv = ['/usr/bin/gdb', '--batch', '-x', str(script), '--args', *command]
    budget = folder / 'budget_registration_v1.json'
    registration = dict(schema='SIM5090_ONE_NATIVE_SIGBUS_REPRODUCTION_V1',
        owner_authorization=primary['owner_authorization'],maximum_new_launches=1,
        maximum_recorded_physics_steps=60000,physics_wall_limit_s=900,external_timeout_s=1100,
        original_launch_sha256=sha(launch),debugger_command=argv,debugger_script_sha256=sha(script),
        source_sha256=sha(__file__),legacy_ledgers_reset=False,formal_dataset_admission=False)
    if budget.exists() and read(budget)!=registration:raise ValueError('Native debug increment changed')
    if not budget.exists():write(budget,registration)
    state_path = folder / 'state.json'
    result_path = folder / 'actual_result_v1.json'
    if result_path.exists():return
    if raw.exists():raise ValueError('Interrupted debugger raw preserved; no repeat or overwrite')
    write(state_path,dict(schema='SIM5090_NATIVE_DEBUG_CONTROL_QUEUE_V1',queue_name=QUEUE,status='RUNNING',
        mode='physics',active=raw.name,completed=[],source_sha256=primary['source_sha256'],runner_sha256=primary['runner_sha256']))
    with (folder/'native_debugger.log').open('x') as log:
        child=subprocess.Popen(argv,cwd=ROOT,env=runtime_environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:debugger_code=child.wait(timeout=1100);timeout=False
        except subprocess.TimeoutExpired:
            timeout=True;os.killpg(child.pid,signal.SIGKILL);debugger_code=child.wait()
    recorded = read(event) if event.exists() else dict(signal=None,inferior_exit_code=None)
    summary=read(raw/'summary.json') if (raw/'summary.json').exists() else {}
    row=dict(run_id=raw.name,raw_path=str(raw.relative_to(ROOT)),mode='physics',return_code=recorded['inferior_exit_code'],
        debugger_return_code=debugger_code,debugger_intercepted_signal=recorded['signal'],timed_out=timeout,
        status=summary.get('status','NATIVE_DEBUG_FAILURE'),hard_stop=summary.get('hard_stop'),
        physics_steps=summary.get('actual_physics_steps'),formal_episode=False,debugger_log_sha256=sha(folder/'native_debugger.log'))
    if summary and not timeout and not recorded['signal']:
        row['video']=capture_natural_video(raw,runtime_environment(),folder,900)
    write(result_path,row)
    write(state_path,dict(schema='SIM5090_NATIVE_DEBUG_CONTROL_QUEUE_V1',queue_name=QUEUE,status='QUEUE_COMPLETE',mode='physics',
        active=None,completed=[row],source_sha256=primary['source_sha256'],runner_sha256=primary['runner_sha256'],
        budget_sha256=sha(budget),exact_resume_command=shlex.join([sys.executable,str(Path(__file__).resolve())]),
        research_complete=False,debugger_and_inferior_status_are_distinct=True))
    print('ACTUAL_NATIVE_DEBUG_RESULT',row,flush=True)


if __name__=='__main__':main()

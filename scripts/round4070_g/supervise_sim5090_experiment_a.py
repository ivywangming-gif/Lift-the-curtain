"""Serialized actual Experiment A work, recoverable across Codex sessions.

This executes real workers; it is not a read-only monitor. Each child uses the
existing coordinator and single-Kit locks. A failed render does not cancel
independent physics work; a common physics/initialization fault stops dependent
expansion. No identical task ID or completed render is rerun.
"""
import os
from pathlib import Path
import subprocess
import sys
from run_sim5090_core_v4_experiment_a import A,ROOT,queue,read,write


def main():
    journal=A/'SUPERVISOR_EVENTS.jsonl'
    events=[]
    def save(stage,status,**extra):
        event=dict(utc=queue.now(),stage=stage,status=status,pid=os.getpid(),**extra)
        events.append(event)
        with journal.open('a')as f:
            import json
            f.write(json.dumps(event)+'\n')
        write(A/'SUPERVISOR_CHECKPOINT.json',dict(current=event,session_events=events,research_complete=False))
    def child(stage,script,*args,required=True):
        cmd=[sys.executable,'-u',str(ROOT/'scripts/round4070_g'/script),*args]
        save(stage,'RUNNING_OR_WAITING_FOR_EXISTING_COORDINATOR_LOCK',argv=cmd)
        with (A/'supervisor.log').open('a')as log:
            result=subprocess.run(cmd,cwd=ROOT,env=queue.runtime_environment(),stdout=log,stderr=subprocess.STDOUT)
        save(stage,'FINISHED'if result.returncode==0 else'FAILED',returncode=result.returncode)
        if result.returncode and required:
            raise RuntimeError(f'{stage}: inspect preserved supervisor.log; no automatic identical retry')
    child('INTERMEDIATE_ACTUAL_ONLINE_VIDEOS','render_sim5090_experiment_a.py','--kind','online',required=False)
    child('INITIAL_NINE_FAMILY_PHYSICS_PANEL','run_sim5090_core_v4_experiment_a.py','--stage','run')
    child('INDEPENDENT_REFERENCE_VIDEO','render_sim5090_experiment_a.py','--kind','reference',required=False)
    child('SHARED_PREFIXES_AND_REGISTERED_EXPANSION','run_sim5090_core_v4_experiment_a.py','--stage','expand')
    save('CURRENT_IMPLEMENTED_QUEUE','DISPOSED_RESEARCH_NOT_COMPLETE',next='Review actual support and failures; A2 needs independent episode-level Calibration; no Test/Confirmation opened')


if __name__=='__main__':main()

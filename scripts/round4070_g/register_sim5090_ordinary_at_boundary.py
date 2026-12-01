"""Register one concrete request at a safe queue boundary, without Kit retries."""
import argparse
import time
from pathlib import Path
from run_sim5090_ordinary_skills_queue import OUT, read, register, versions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    args=parser.parse_args();payload=read(args.request)
    ids={job['id'] for job in payload['jobs']}
    started=time.monotonic()
    while time.monotonic()-started<1800:
        previous=versions()
        registered={job['id'] for job in read(previous[-1])['jobs']} if previous else set()
        if ids<=registered:
            print('ALREADY_REGISTERED_NO_REPLAY',sorted(ids),flush=True);return
        if ids&registered:raise RuntimeError('Partially registered request; inspect without replay')
        try:
            result=register(payload['jobs'],payload['reason'],rolling=True)
        except BlockingIOError:
            time.sleep(10);continue  # Another real worker owns queue.lock.
        print('REGISTERED_AT_PHYSICS_BOUNDARY',result['manifest_path'],flush=True);return
    raise RuntimeError('QUEUE_BOUNDARY_WAIT_LIMIT_NO_NATIVE_STARTED')


if __name__=='__main__':main()

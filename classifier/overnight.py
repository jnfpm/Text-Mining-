"""Run the isolated project comparison at low priority while Windows is plugged in."""

import argparse
import ctypes
import os
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import psutil
from threadpoolctl import threadpool_limits

from .classifier import run
from .experiment_log import RESULTS, save


def wait_for_resources(required_gib, previous, status):
    while True:
        battery = psutil.sensors_battery()
        available = psutil.virtual_memory().available / 2**30
        if battery is not None and not battery.power_plugged:
            reason = "waiting for AC power"
        elif previous and previous.is_running():
            reason = f"waiting for existing search PID {previous.pid}"
        elif available < required_gib:
            reason = f"waiting for memory, {available:.1f} GiB free"
        else:
            return
        status(reason)
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, help="Give this existing job priority over the full run")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prior = None
    if args.wait_pid and psutil.pid_exists(args.wait_pid):
        prior = psutil.Process(args.wait_pid)
    RESULTS.mkdir(exist_ok=True, parents=True)
    job = RESULTS / f"overnight_{os.getpid()}.json"

    def status(message):
        item = dict(pid=os.getpid(), time=datetime.now().isoformat(timespec="seconds"),
                    message=message, idle_sleep_request=awake)
        save(job, item)
        print(item, flush=True)

    awake = False
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        # Keep the system awake during idle time without changing the power plan.
        request = ctypes.windll.kernel32.SetThreadExecutionState
        request.argtypes = [ctypes.c_uint]
        request.restype = ctypes.c_uint
        awake = bool(request(0x80000001))

    try:
        for sample in ([0] if args.full_only else [15000, 0]):
            wait_for_resources(7 if sample else 32, None if sample else prior, status)
            label = "15k development benchmark" if sample else "full comparison, holdout and local submission"
            status(label)
            options = SimpleNamespace(sample=sample, experiment="comparison", confirm=not sample,
                                      submission=None if sample else "best",
                                      note="Overnight " + label, resume=args.resume)
            with threadpool_limits(limits=2):
                try:
                    run(options)
                except ValueError as error:
                    if not args.resume or "No matching run" not in str(error):
                        raise
                    options.resume = False
                    run(options)
        status("complete")
    except BaseException:
        status(traceback.format_exc())
        raise
    finally:
        if awake:
            request(0x80000000)


if __name__ == "__main__":
    main()

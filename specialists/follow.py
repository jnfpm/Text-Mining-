"""Check one fixed voting rule once the overnight benchmark has released its resources."""

import argparse
from datetime import datetime
import time

import psutil
from threadpoolctl import threadpool_limits

from classifier.experiment_log import RESULTS, read
from .compare import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("model")
    parser.add_argument("variant")
    args = parser.parse_args()
    state = RESULTS / f"overnight_{args.pid}.json"
    worker = psutil.Process(args.pid)
    started = datetime.fromtimestamp(worker.create_time())
    print("Waiting for", state, args.model, args.variant, flush=True)
    while read(state)["message"] != "complete":
        if not worker.is_running():
            raise SystemExit("Parent stopped before completion")
        time.sleep(60)

    for path in sorted((RESULTS / "experiments").glob("*/run.json"), reverse=True):
        info = read(path)
        if datetime.fromisoformat(info["start"]) < started:
            break
        settings = info["settings"]
        if settings["group"] == "comparison" and settings["submission"] == "best":
            if read(path.parent / "status.json")["status"] == "done":
                print("Checking", path.parent, flush=True)
                with threadpool_limits(limits=2):
                    compare(path.parent, [args.model], args.variant)
                return
    raise SystemExit("No completed full run found")


if __name__ == "__main__":
    main()

# Benchmark runner - waits until the other jobs finish, then runs notebooks/benchmark_tests.ipynb
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

from tools.keep_awake import keep_computer_awake

NOTEBOOK_FILE = PROJECT_FOLDER / "notebooks" / "benchmark_tests.ipynb"
STATUS_FILE = PROJECT_FOLDER / "data" / "benchmark_tests" / "run_status.json"
OTHER_JOBS = ["final_search.py", "run_classifier.py"]
CHECK_SECONDS = 60
QUIET_CHECKS_NEEDED = 5
CELL_TIMEOUT_SECONDS = 6 * 60 * 60


def log(message):
    """prints a message with the time in front"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{now} {message}", flush=True)


def save_status(values):
    """writes the run status so it can be checked from outside"""
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(values, indent=2), encoding="utf-8")


def other_job_is_running():
    """returns True while the search or the classifier notebook run is still working"""
    command = ["powershell", "-NoProfile", "-Command",
               "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    for job in OTHER_JOBS:
        if job in result.stdout:
            return True
    return False


def wait_for_other_jobs():
    """waits until no other job has been seen for several checks in a row"""
    quiet_checks = 0
    while quiet_checks < QUIET_CHECKS_NEEDED:
        if other_job_is_running():
            quiet_checks = 0
        else:
            quiet_checks = quiet_checks + 1
        time.sleep(CHECK_SECONDS)
    log("No other job for five minutes, starting the benchmarks")


def run_notebook():
    """runs every cell and saves the notebook after each one"""
    notebook = nbformat.read(NOTEBOOK_FILE, as_version=4)
    started = time.time()

    def after_cell(cell, cell_index, execute_reply):
        minutes = round((time.time() - started) / 60, 1)
        log(f"finished cell {cell_index} after {minutes} minutes")
        save_status({"status": "running", "cell": cell_index, "minutes": minutes})
        nbformat.write(notebook, NOTEBOOK_FILE)

    client = NotebookClient(notebook, timeout=CELL_TIMEOUT_SECONDS, kernel_name="python3",
                            on_cell_executed=after_cell)
    try:
        client.execute(cwd=str(NOTEBOOK_FILE.parent))
    finally:
        nbformat.write(notebook, NOTEBOOK_FILE)
    minutes = round((time.time() - started) / 60, 1)
    save_status({"status": "done", "minutes": minutes})
    log(f"Benchmarks done in {minutes} minutes")


if __name__ == "__main__":
    keep_computer_awake()
    save_status({"status": "waiting for other jobs"})
    log("Waiting for final_search.py and run_classifier.py to finish")
    wait_for_other_jobs()
    try:
        run_notebook()
    except Exception as error:
        save_status({"status": "failed", "error": str(error)[:2000]})
        log(f"FAILED: {error}")
        raise

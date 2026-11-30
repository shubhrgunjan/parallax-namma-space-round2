"""Attach read-only activity reporting to a server job that is already running."""
import argparse
from pathlib import Path
import sys
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.activity import sample_activity, save_activity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", required=True)
    parser.add_argument("--space", required=True)
    parser.add_argument("--processed", required=True)
    args = parser.parse_args()
    first_started = None
    failures = 0
    while True:
        try:
            response = requests.get(f"{args.api}/api/spaces/{args.space}", timeout=5)
            response.raise_for_status()
            job = response.json()["job"]
            stage = job["stages"]["poses"]
            if job["state"] != "running" or stage["state"] != "running":
                break
            started = stage.get("started")
            if first_started is not None and started != first_started:
                break  # don't attach stale counters to a different attempt
            first_started = started
            data = sample_activity(args.processed, started)
            save_activity(args.processed, data)
            print(f"{data['phase']}: {data.get('pairs', 0):,} pairs checked", flush=True)
            failures = 0
        except Exception as error:
            failures += 1
            print(type(error).__name__, flush=True)
            if failures >= 6:
                break
        time.sleep(10)
    save_activity(args.processed, {"kind": "colmap-activity", "active": False})


if __name__ == "__main__":
    main()

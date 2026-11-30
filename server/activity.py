"""Read-only COLMAP activity counters; matching has no known total work size."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time


PHASES = {"feature_extractor": "Extracting camera features", "sequential_matcher": "Sequential feature matching",
          "exhaustive_matcher": "Exhaustive feature matching", "transitive_matcher": "Transitive feature matching",
          "mapper": "Reconstructing cameras", "global_mapper": "Reconstructing cameras"}


def sample_activity(processed_dir, started, command=None):
    db = Path(processed_dir) / "colmap/database.db"
    if command is None:
        # The standalone observer attaches to the already-running job without
        # changing its process or connecting to its CUDA context.
        lines = subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "args="], text=True).splitlines()
        command = next((line.split() for line in lines if line.split()
                        and Path(line.split()[0]).name == "colmap" and str(db) in line.split()), [])
    phase = next((name for arg, name in PHASES.items() if arg in command), "Camera reconstruction")
    result = {"kind": "colmap-activity", "stage": "poses", "stageStarted": started,
              "updatedAt": time.time(), "phase": phase, "active": True}
    if db.exists():
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1) as connection:
            for table, key in [("images", "images"), ("keypoints", "featureImages"), ("matches", "pairs")]:
                result[key] = connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    return result


def save_activity(processed_dir, activity):
    preview = Path(processed_dir).parent / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    destination = preview / "train.json"
    temporary = preview / f".activity-{os.getpid()}.json"
    temporary.write_text(json.dumps(activity))
    os.replace(temporary, destination)


@contextmanager
def monitor_colmap(processed_dir, reporter):
    started = getattr(reporter, "stages", {}).get("poses", {}).get("started")
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                proc = getattr(reporter, "proc", None)
                command = list(proc.args) if proc is not None else []
                save_activity(processed_dir, sample_activity(processed_dir, started, command))
            except (OSError, sqlite3.Error):
                pass  # activity must never fail or slow the reconstruction
            stop.wait(10)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=3)
        try:
            save_activity(processed_dir, {"kind": "colmap-activity", "active": False})
        except OSError:
            pass

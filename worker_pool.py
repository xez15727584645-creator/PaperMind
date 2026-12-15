"""Supervise stable Redis consumer slots on a single shared SQLite host."""
import signal
import subprocess
import sys
import time

from jobs import WORKERS


def run_pool(serve=None):
    children = {}
    failures = {}
    try:
        for slot in range(WORKERS):
            children[slot] = launch(slot)
        if serve:
            children["api"] = subprocess.Popen(serve)
        while True:
            time.sleep(.5)
            for slot, child in children.items():
                if child.poll() is None:
                    continue
                if slot == "api":
                    raise SystemExit(child.returncode)
                now = time.monotonic()
                recent = [t for t in failures.get(slot, []) if now - t < 60]
                if len(recent) >= 3:
                    raise RuntimeError(f"Repeated failures in slot {slot}; check Redis and the DB lock")
                failures[slot] = recent + [now]
                print(f"Restarting worker {slot} after exit {child.returncode}", flush=True)
                children[slot] = launch(slot)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def launch(slot):
    return subprocess.Popen([sys.executable, "jobs.py", "--slot", str(slot)])


def shutdown(signum, frame):
    raise SystemExit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    run_pool()

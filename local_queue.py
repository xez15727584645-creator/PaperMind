"""Windows local supervisor: use external Redis or a verified portable distribution."""
import os
from pathlib import Path
import subprocess
import sys
import time

import uvicorn
import redis


def main():
    processes = []
    try:
        if not os.environ.get("PAPERMIND_REDIS"):
            from fetch_models import fetch
            import zipfile
            name = "Redis-8.12.2-Windows-x64-msys2"
            archive = Path("reports/redis.zip")
            fetch((archive, "https://github.com/redis-windows/redis-windows/releases/download/"
                   f"8.12.2/{name}.zip",
                   "885bbe7c561448d65b7330a74b173a215a9003ef6299eaf765d6e0f9f775c16a"))
            binary = Path("reports/redis", name, "redis-server.exe").resolve()
            if not binary.exists():
                with zipfile.ZipFile(archive) as bundle:
                    bundle.extractall("reports/redis")
            data = Path(os.getenv("PAPERMIND_DB", Path.home() / ".papermind/library.db"))
            folder = data.parent / (data.name + ".redis")
            folder.mkdir(parents=True, exist_ok=True)
            os.environ["PAPERMIND_REDIS"] = "redis://127.0.0.1:16380/0"
            processes.append(subprocess.Popen([str(binary), "--bind", "127.0.0.1", "--port", "16380",
                                               "--appendonly", "yes", "--logfile", "redis.log"],
                                              cwd=folder, creationflags=subprocess.CREATE_NO_WINDOW))
        client = redis.Redis.from_url(os.environ["PAPERMIND_REDIS"], socket_connect_timeout=1)
        for _ in range(30):
            if processes and processes[0].poll() is not None:
                raise RuntimeError("Redis stopped. Check port 16380.")
            try:
                if client.ping():
                    break
            except redis.RedisError:
                time.sleep(.3)
        else:
            raise TimeoutError("Redis startup failed")
        client.close()
        processes.append(subprocess.Popen([sys.executable, "jobs.py"]))
        time.sleep(2)
        if processes[-1].poll() is not None:
            raise RuntimeError("Worker failed to start")
        uvicorn.run("service:api", host="127.0.0.1", port=8765)
    finally:
        for child in reversed(processes):
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


if __name__ == "__main__":
    main()

"""Launch an isolated local model for a reproducible benchmark pass."""
import argparse
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

from compare_qa import infer, SOURCES, POLICIES


def run(model, engine, policies, splits):
    binary = Path(engine).resolve()
    filename = SOURCES[model]
    path = Path("reports/models") / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    cmd = [str(binary), "-m", str(path), "--alias", filename, "--host", "127.0.0.1",
           "--port", "18765", "-c", "8192", "-t", "4", "-np", "1", "-ngl", "auto"]
    with (path.parent.parent / f"{model}-engine.log").open("w") as log:
        process = subprocess.Popen(cmd, stderr=log, stdout=log)
        try:
            for _ in range(90):
                if process.poll() is not None:
                    raise RuntimeError("Server exited. Check port 18765 and the engine log.")
                try:
                    with urlopen("http://127.0.0.1:18765/health", timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server startup timed out")
            for policy in policies:
                for split in splits:
                    infer(model, policy, split)
        finally:
            process.terminate()
            process.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("--engine", default="reports/engine/llama-server.exe")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=["evidence"])
    parser.add_argument("--splits", nargs="+", choices=["dev", "eval", "english"], default=["dev", "eval", "english"])
    args = parser.parse_args()
    run(args.model, args.engine, args.policies, args.splits)

"""Install checksum-pinned retrieval models and optional Qwen / evaluation data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

MODELS = {
    "encoder": ("Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9",
                "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
                "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    "rerank": ("Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec",
               "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
               "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe"),
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch(job):
    target, url, sha = job
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and digest(target) == sha:
        return
    tmp = target.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "1200",
                    url, "-o", str(tmp)], check=True)
    if digest(tmp) != sha:
        raise ValueError(f"Unexpected checksum: {target}")
    tmp.replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen3", action="store_true")
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--scifact", action="store_true")
    parser.add_argument("--squad", action="store_true")
    args = parser.parse_args()
    jobs = []
    for role, (repo, tokenizer_sha, graph_sha) in MODELS.items():
        folder = Path("reports/models") / role
        for name, sha in [("tokenizer.json", tokenizer_sha), ("onnx/model_quantized.onnx", graph_sha)]:
            jobs.append((folder / Path(name).name, f"https://huggingface.co/{repo}/{name}", sha))
    if args.qwen3:
        jobs.append((Path("reports/models/q3.gguf"),
                     "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/"
                     "a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                     "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"))
    if args.qwen:
        jobs.append((Path("reports/models/qwen.gguf"),
                     "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                     "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"))
    if args.squad:
        from qa_dataset import ARCHIVE, DIGEST
        jobs.append((ARCHIVE, "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json", DIGEST))
    if args.scifact:
        jobs.append((Path("reports/scifact.zip"),
                     "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
                     "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))

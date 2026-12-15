"""Package / fetch the model and embedding artifacts that CI needs (ADR 0005).

CI does not install torch and does not re-embed the catalog. It downloads the project's ONNX exports
and the exported embedding cache from a GitHub release of this (private) repository, and
checks every file against the sha256 pinned in the committed `artifacts.lock.json`.

  uv run python jobs/artifacts.py package   # local: build dist/<tag>/ and write the lock file
  gh release create <tag> dist/<tag>/* ...  # local: publish (manual, reviewed step)
  uv run python jobs/artifacts.py fetch     # CI: download, verify, unpack
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from search.config import ROOT, get_settings

LOCK = ROOT / "artifacts.lock.json"
TAG = "models-v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package() -> None:
    s = get_settings()
    e = s.embed
    out = ROOT / "dist" / TAG
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for spec in (e.bi_encoder, e.cross_encoder):
        src = e.onnx_dir / spec.name
        tar_path = out / f"{spec.name}.tar"
        with tarfile.open(tar_path, "w") as tar:
            for name in ("manifest.json", "model.onnx", "tokenizer.json"):
                info = tar.gettarinfo(src / name, arcname=f"{spec.name}/{name}")
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                with (src / name).open("rb") as f:
                    tar.addfile(info, f)
        files[tar_path.name] = sha256(tar_path)
    emb = e.cache_dir / f"{e.embedding_version()}.npz"
    target = out / f"embeddings-{emb.name}"
    target.write_bytes(emb.read_bytes())
    files[target.name] = sha256(target)
    lock = {"repo": "Esha-ctrl/resilient-product-search", "tag": TAG, "sha256": files}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(lock, indent=2))


def fetch() -> None:
    s = get_settings()
    e = s.embed
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        dl = Path(tmp)
        subprocess.run(
            ["gh", "release", "download", lock["tag"], "-R", lock["repo"], "-D", str(dl)],
            check=True,
        )
        for name, digest in lock["sha256"].items():
            if sha256(dl / name) != digest:
                sys.exit(f"{name}: sha256 mismatch, refusing to use it")
        for name in lock["sha256"]:
            path = dl / name
            if name.endswith(".tar"):
                e.onnx_dir.mkdir(parents=True, exist_ok=True)
                with tarfile.open(path) as tar:
                    tar.extractall(e.onnx_dir, filter="data")
            elif name.startswith("embeddings-"):
                e.cache_dir.mkdir(parents=True, exist_ok=True)
                (e.cache_dir / name.removeprefix("embeddings-")).write_bytes(path.read_bytes())
    print(f"fetched and verified {len(lock['sha256'])} artifacts from {lock['tag']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("package", "fetch"))
    {"package": package, "fetch": fetch}[ap.parse_args().action]()

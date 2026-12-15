"""Export an own fine-tuned bi-encoder checkpoint to ONNX, with a parity check (phase 5).

  uv run --group embed python jobs/export_finetuned.py --run bi-clicks-full-3000 --name ft-clicks

Identity: repo `local/<run>`, revision = sha256 of the checkpoint's model.safetensors, so the
embedding version, the encoder manifest and the serving-bundle check all name the exact
weights. Parity: the ONNX encoder (project pooling) must match the PyTorch encoder within 1e-4.
"""

import argparse
import hashlib
import json

import numpy as np
import torch

from search.config import ROOT, ModelSpec, get_settings
from search.embed.export import export
from search.embed.onnx_models import BiEncoder
from search.train.bi_encoder import Encoder

SAMPLE = [
    "wireless mouse for laptop",
    "Logitech M185 Wireless Mouse, 2.4GHz with USB Mini Receiver. Brand: Logitech",
    "stainless steel water bottle 32 oz",
]


def spec_for(run: str, name: str) -> ModelSpec:
    weights = ROOT / "models" / "finetuned" / run / "model.safetensors"
    return ModelSpec(
        repo=f"local/{run}", revision=hashlib.sha256(weights.read_bytes()).hexdigest(), name=name
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bi-clicks-full-3000")
    ap.add_argument("--name", default="ft-clicks")
    args = ap.parse_args()
    s = get_settings().embed
    torch.manual_seed(0)
    src = ROOT / "models" / "finetuned" / args.run
    spec = spec_for(args.run, args.name)
    out = s.onnx_dir / spec.name
    enc = Encoder(src)
    export(enc.bert, "last_hidden_state", out, src, spec, "last_hidden_state")
    with torch.inference_mode():
        ref = enc.eval()(SAMPLE, s.doc_max_tokens).numpy()
    ours = BiEncoder(out, max_len=s.doc_max_tokens, threads=1).encode(SAMPLE)
    diff = float(np.abs(ref - ours).max())
    print(json.dumps({"encoder": spec.name, "repo": spec.repo, "revision": spec.revision}))
    print(json.dumps({"max_abs_diff": diff}))
    if diff > 1e-4:
        raise SystemExit("ONNX parity check failed")
    print("parity OK")

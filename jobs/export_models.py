"""Download the pinned models (safetensors only) and export them to ONNX, with a parity check.

Needs the `embed` dependency group (torch, sentence-transformers, onnx):
    uv run --group embed python jobs/export_models.py

Security (docs/principles.md §5): pinned commit hashes, safetensors only, no pickle files,
trust_remote_code=False. Parity: ONNX outputs (with the project's pooling) must match the
sentence-transformers reference within 1e-4, or the export fails.
"""

import json

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder as StCrossEncoder
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoModelForSequenceClassification

from search.config import ModelSpec, get_settings
from search.embed.export import export
from search.embed.onnx_models import BiEncoder, CrossEncoder

ALLOW = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]
SAMPLE = [
    "wireless mouse for laptop",
    "Logitech M185 Wireless Mouse, 2.4GHz with USB Mini Receiver. Brand: Logitech",
    "stainless steel water bottle 32 oz",
]


def download(spec: ModelSpec, hf_dir) -> str:
    path = snapshot_download(
        spec.repo,
        revision=spec.revision,
        local_dir=hf_dir / spec.repo.split("/")[1],
        allow_patterns=ALLOW,
    )
    return path


if __name__ == "__main__":
    s = get_settings().embed
    torch.manual_seed(0)

    bi_src = download(s.bi_encoder, s.hf_dir)
    bi_out = s.onnx_dir / s.bi_encoder.name
    export(
        AutoModel.from_pretrained(bi_src, use_safetensors=True, trust_remote_code=False),
        "last_hidden_state",
        bi_out,
        bi_src,
        s.bi_encoder,
        "last_hidden_state",
    )
    ref = SentenceTransformer(bi_src, trust_remote_code=False, device="cpu").encode(
        SAMPLE, normalize_embeddings=True
    )
    ours = BiEncoder(bi_out, max_len=256, threads=1).encode(SAMPLE)
    bi_diff = float(np.abs(ref - ours).max())

    ce_src = download(s.cross_encoder, s.hf_dir)
    ce_out = s.onnx_dir / s.cross_encoder.name
    export(
        AutoModelForSequenceClassification.from_pretrained(
            ce_src, use_safetensors=True, trust_remote_code=False
        ),
        "logits",
        ce_out,
        ce_src,
        s.cross_encoder,
        "logits",
    )
    pairs = [(SAMPLE[0], SAMPLE[1]), (SAMPLE[0], SAMPLE[2])]
    ce_ref = StCrossEncoder(ce_src, trust_remote_code=False, device="cpu").predict(
        pairs, activation_fn=torch.nn.Identity()
    )
    ce_ours = CrossEncoder(ce_out, max_len=512, threads=1).score(SAMPLE[0], [SAMPLE[1], SAMPLE[2]])
    ce_diff = float(np.abs(np.asarray(ce_ref) - ce_ours).max())

    print(json.dumps({"bi_encoder_max_abs_diff": bi_diff, "cross_encoder_max_abs_diff": ce_diff}))
    if bi_diff > 1e-4 or ce_diff > 1e-4:
        raise SystemExit("ONNX parity check failed")
    print("parity OK")

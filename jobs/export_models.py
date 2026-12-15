"""Download the pinned models (safetensors only) and export them to ONNX, with a parity check.

Needs the `embed` dependency group (torch, sentence-transformers, onnx):
    uv run --group embed python jobs/export_models.py

Security (docs/principles.md §5): pinned commit hashes, safetensors only, no pickle files,
trust_remote_code=False. Parity: ONNX outputs (with the project's pooling) must match the
sentence-transformers reference within 1e-4, or the export fails.
"""

import hashlib
import json
import shutil

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder as StCrossEncoder
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoModelForSequenceClassification

from search.config import ModelSpec, get_settings
from search.embed.onnx_models import BiEncoder, CrossEncoder

ALLOW = ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]
NAMES = ["input_ids", "attention_mask", "token_type_ids"]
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


class _Wrap(torch.nn.Module):
    def __init__(self, model, attr: str) -> None:
        super().__init__()
        self.model, self.attr = model, attr

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        return getattr(out, self.attr)


def export(model, attr: str, out_dir, src_dir, spec: ModelSpec, output: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = torch.ones((2, 8), dtype=torch.long)
    torch.onnx.export(
        _Wrap(model.eval(), attr),
        (ids, ids, torch.zeros_like(ids)),
        str(out_dir / "model.onnx"),
        dynamo=False,
        input_names=NAMES,
        output_names=[output],
        opset_version=17,
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in [*NAMES, output]},
    )
    shutil.copy(src_dir + "/tokenizer.json", out_dir / "tokenizer.json")
    files = ["model.onnx", "tokenizer.json"]
    manifest = {
        "repo": spec.repo,
        "revision": spec.revision,
        "exported_with": {"torch": torch.__version__},
        "sha256": {f: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for f in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")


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

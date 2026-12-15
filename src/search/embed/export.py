"""ONNX export of a transformer with a sha256 manifest (local only: needs torch, `embed` group).

Used by jobs/export_models.py (pinned Hugging Face models) and jobs/export_finetuned.py (own
fine-tuned checkpoints). The manifest's repo + revision identify the model; serving checks
the sha256 of every file before loading (search.embed.onnx_models.verify_manifest).
"""

import hashlib
import json
import shutil
from pathlib import Path

import torch

from search.config import ModelSpec

NAMES = ["input_ids", "attention_mask", "token_type_ids"]


class _Wrap(torch.nn.Module):
    def __init__(self, model, attr: str) -> None:
        super().__init__()
        self.model, self.attr = model, attr

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        return getattr(out, self.attr)


def export(model, attr: str, out_dir: Path, src_dir, spec: ModelSpec, output: str) -> None:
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
    shutil.copy(Path(src_dir) / "tokenizer.json", out_dir / "tokenizer.json")
    files = ["model.onnx", "tokenizer.json"]
    manifest = {
        "repo": spec.repo,
        "revision": spec.revision,
        "exported_with": {"torch": torch.__version__},
        "sha256": {f: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for f in files},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")

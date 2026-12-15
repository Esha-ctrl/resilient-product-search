"""ONNX Runtime inference for the bi-encoder and cross-encoder (CPU, no torch at serving time).

Both models are project-built ONNX exports of pinned safetensors weights (jobs/export_models.py).
Bi-encoder: mean pooling over the attention mask + L2 normalisation, as in
sentence-transformers' all-MiniLM-L6-v2 (verified by the export parity check).
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _tokenizer(path: Path, max_len: int) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    tok.enable_truncation(max_length=max_len)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok


def _inputs(encodings) -> dict[str, np.ndarray]:
    return {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
    }


def verify_manifest(model_dir: Path) -> dict:
    """Check every file listed in manifest.json against its sha256. Raises on mismatch."""
    import hashlib

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        actual = hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"{model_dir / name}: sha256 mismatch")
    return manifest


class BiEncoder:
    def __init__(self, model_dir: Path, max_len: int, threads: int) -> None:
        self.manifest = verify_manifest(model_dir)
        self.session = _session(model_dir / "model.onnx", threads)
        self.tokenizer = _tokenizer(model_dir / "tokenizer.json", max_len)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """L2-normalised embeddings, one row per text, in input order.

        Texts are batched in length order to minimise padding (about 1.6x faster on the
        catalog); results are returned in the original order.
        """
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        chunks = []
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            enc = self.tokenizer.encode_batch([texts[j] for j in idx])
            feeds = _inputs(enc)
            hidden = self.session.run(None, feeds)[0]
            mask = feeds["attention_mask"][..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            chunks.append((idx, pooled / np.clip(norm, 1e-12, None)))
        out = np.zeros((len(texts), chunks[0][1].shape[1]), dtype=np.float32)
        for idx, vecs in chunks:
            out[idx] = vecs
        return out


class CrossEncoder:
    def __init__(self, model_dir: Path, max_len: int, threads: int) -> None:
        self.manifest = verify_manifest(model_dir)
        self.session = _session(model_dir / "model.onnx", threads)
        self.tokenizer = _tokenizer(model_dir / "tokenizer.json", max_len)

    def score(self, query: str, docs: list[str], batch_size: int = 32) -> np.ndarray:
        """Relevance logit per (query, doc) pair."""
        out = []
        for i in range(0, len(docs), batch_size):
            enc = self.tokenizer.encode_batch([(query, d) for d in docs[i : i + batch_size]])
            out.append(self.session.run(None, _inputs(enc))[0][:, 0])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def doc_text(title: str, brand: str, color: str, bullet_point: str) -> str:
    """Text embedded per product (doc_text_version t1): title, brand, colour, bullet points.

    Descriptions are left out: half the catalog has none, and the token budget (128) is better
    spent on title and bullets. Changing this function requires bumping doc_text_version.
    """
    parts = [title, f"Brand: {brand}" if brand else "", f"Color: {color}" if color else ""]
    parts.append(bullet_point)
    return ". ".join(p for p in parts if p)


def ce_text(title: str, brand: str) -> str:
    """Product text the cross-encoder sees (the KDD Cup baseline used query + title)."""
    return f"{title} ({brand})" if brand else title

"""Own PyTorch training loop for the bi-encoder (phase 4). Local only: needs the `embed`
dependency group (torch, transformers); never imported by serving or CI.

- Loss: InfoNCE over in-batch negatives plus one BM25-mined hard negative per query
  (the same objective as sentence-transformers' MultipleNegativesRankingLoss), optionally
  weighted per example (IPW weights for click-trained models).
- AdamW, linear warmup + cosine decay, gradient clipping, fixed seeds.
- Variants: full fine-tune, freeze the bottom N transformer layers, or LoRA (own
  implementation below: low-rank update on the attention projections, base weights frozen).
- Weights loaded from pinned safetensors only; checkpoints saved as safetensors.
"""

import ctypes
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from search.train.data import Example


@dataclass
class TrainConfig:
    source: str = "labels"  # labels | clicks
    variant: str = "full"  # full | freeze | lora
    freeze_layers: int = 3  # for variant=freeze: embeddings + bottom N layers frozen
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_targets: tuple[str, ...] = ("query", "key", "value")
    max_pairs: int = 256  # cap on training pairs (small by default; see the phase 4 plan)
    batch_size: int = 16
    epochs: int = 1
    lr: float = 2e-5  # full / freeze; LoRA uses lora_lr
    lora_lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    scale: float = 20.0  # 1 / temperature for cosine logits (sentence-transformers default)
    query_max_tokens: int = 32
    doc_max_tokens: int = 128
    threads: int = 8
    seed: int = 42
    extra: dict = field(default_factory=dict)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def peak_rss_mb() -> float | None:
    """Peak working set of this process (Windows), else max RSS (Unix); None if unknown."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        get_info = kernel32.K32GetProcessMemoryInfo
        get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        if get_info(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 1e6
        return None
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3
    except ImportError:
        return None


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B(A(dropout(x))); W frozen, A random, B zero (starts at W)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling

    def merged(self) -> nn.Linear:
        """A plain Linear with the low-rank update folded in (for export / serving)."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=True)
        with torch.no_grad():
            delta = (self.lora_b.weight @ self.lora_a.weight) * self.scaling
            out.weight.copy_(self.base.weight + delta)
            out.bias.copy_(self.base.bias)
        return out


def apply_lora(model: nn.Module, cfg: TrainConfig) -> int:
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in cfg.lora_targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, cfg.lora_rank, cfg.lora_alpha))
                n += 1
    return n


def merge_lora(model: nn.Module) -> None:
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())


def apply_freeze(model: nn.Module, n_layers: int) -> None:
    for p in model.embeddings.parameters():
        p.requires_grad = False
    for layer in model.encoder.layer[:n_layers]:
        for p in layer.parameters():
            p.requires_grad = False


class Encoder(nn.Module):
    """HF BERT + mean pooling + L2 normalisation (matches the served ONNX pipeline)."""

    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.bert = AutoModel.from_pretrained(
            model_dir, use_safetensors=True, trust_remote_code=False
        )

    def forward(self, texts: list[str], max_len: int) -> torch.Tensor:
        t = self.tokenizer(
            texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        )
        hidden = self.bert(**t).last_hidden_state
        mask = t["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return nn.functional.normalize(pooled, dim=-1)


def info_nce(
    q: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor, w: torch.Tensor, scale: float
) -> torch.Tensor:
    """Each query against all positives and hard negatives in the batch; target = its own
    positive. Mean of per-example losses weighted by w (normalised to mean 1)."""
    docs = torch.cat([pos, neg], dim=0)  # (2B, d)
    logits = scale * q @ docs.T  # (B, 2B)
    target = torch.arange(q.shape[0])
    losses = nn.functional.cross_entropy(logits, target, reduction="none")
    return (losses * (w / w.mean())).mean()


def lr_lambda(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train(
    examples: list[Example], model_dir: Path, cfg: TrainConfig, log_every: int = 5
) -> tuple[Encoder, dict]:
    seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    enc = Encoder(model_dir)
    if cfg.variant == "freeze":
        apply_freeze(enc.bert, cfg.freeze_layers)
    elif cfg.variant == "lora":
        apply_lora(enc.bert, cfg)
    elif cfg.variant != "full":
        raise ValueError(cfg.variant)
    params = [p for p in enc.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in enc.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=cfg.lora_lr if cfg.variant == "lora" else cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    rng = random.Random(cfg.seed)
    steps_per_epoch = len(examples) // cfg.batch_size
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, total, int(cfg.warmup_ratio * total))
    )
    history, t0, step = [], time.perf_counter(), 0
    enc.train()
    for _ in range(cfg.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for b in range(steps_per_epoch):
            batch = [examples[i] for i in order[b * cfg.batch_size : (b + 1) * cfg.batch_size]]
            q = enc([e.query for e in batch], cfg.query_max_tokens)
            pos = enc([e.positive for e in batch], cfg.doc_max_tokens)
            neg = enc([e.negative for e in batch], cfg.doc_max_tokens)
            w = torch.tensor([e.weight for e in batch], dtype=torch.float32)
            loss = info_nce(q, pos, neg, w, cfg.scale)
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            step += 1
            history.append(
                {
                    "step": step,
                    "loss": loss.item(),
                    "grad_norm": float(grad_norm),
                    "lr": sched.get_last_lr()[0],
                }
            )
            if step % log_every == 0 or step == total:
                el = time.perf_counter() - t0
                print(
                    f"step {step}/{total} loss {loss.item():.4f} "
                    f"grad {float(grad_norm):.2f} {step / el:.2f} steps/s",
                    flush=True,
                )
    if cfg.variant == "lora":
        merge_lora(enc.bert)
    enc.eval()
    seconds = time.perf_counter() - t0
    stats = {
        "config": asdict(cfg),
        "n_examples": len(examples),
        "steps": total,
        "train_seconds": round(seconds, 1),
        "pairs_per_second": round(total * cfg.batch_size / seconds, 2) if seconds else None,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "peak_rss_mb": peak_rss_mb(),
        "history": history,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
    }
    return enc, stats


def save(enc: Encoder, out_dir: Path) -> None:
    """Weights as safetensors (never pickle) + tokenizer, loadable by AutoModel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enc.bert.save_pretrained(out_dir, safe_serialization=True)
    enc.tokenizer.save_pretrained(out_dir)

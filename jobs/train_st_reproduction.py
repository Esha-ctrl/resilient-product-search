"""Reproduce the label-trained full fine-tune with sentence-transformers (phase 4).

Local only (`embed` group). Same data, seed, optimizer, schedule, clipping and batch order
as `jobs/train_bi_encoder.py --source labels --variant full`; the model, tokenisation and
loss come from sentence-transformers instead of the own loop:

- model: `SentenceTransformer` loaded from the pinned local snapshot (safetensors only),
- loss: `losses.MultipleNegativesRankingLoss` (scale 20, cosine), anchor / positive /
  hard negative, the library's version of `search.train.bi_encoder.info_nce`.

The high-level `SentenceTransformerTrainer` is not used: it needs the `datasets` and
`accelerate` packages, which this project does not depend on. One difference remains: the
library applies one max sequence length to queries and products (64 tokens here), while the
own loop truncates queries at 32 tokens; ESCI queries are far shorter than either.

Usage: uv run --group embed python -u jobs/train_st_reproduction.py --max-pairs 3000 --save
"""

import argparse
import json
import random
import time

import mlflow
import torch
from sentence_transformers import SentenceTransformer, losses

from search.config import ROOT, get_settings
from search.db import connect_batch
from search.train.bi_encoder import TrainConfig, lr_lambda, peak_rss_mb, seed_everything
from search.train.data import build_examples

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pairs", type=int, default=256)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    cfg = TrainConfig(source="labels", variant="full", max_pairs=args.max_pairs, doc_max_tokens=64)
    with connect_batch(s) as conn:
        conn.autocommit = True
        conn.execute("SET paradedb.planner_warnings = off")
        examples = build_examples(conn, s, cfg.source, cfg.max_pairs, cfg.seed)
    print(f"{len(examples)} examples ({cfg.source})", flush=True)

    seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    model_dir = s.embed.hf_dir / s.embed.bi_encoder.repo.split("/")[1]
    model = SentenceTransformer(
        str(model_dir),
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    model.max_seq_length = cfg.doc_max_tokens
    loss_fn = losses.MultipleNegativesRankingLoss(model, scale=cfg.scale)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(examples) // cfg.batch_size
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: lr_lambda(st, steps, int(cfg.warmup_ratio * steps))
    )
    rng = random.Random(cfg.seed)
    order = list(range(len(examples)))
    rng.shuffle(order)  # same batch order as the own loop (same seed, same call sequence)

    def features(texts: list[str]) -> dict[str, torch.Tensor]:
        return model.tokenize(texts)

    name = f"bi-labels-full-st-{cfg.max_pairs}"
    history, t0 = [], time.perf_counter()
    model.train()
    mlflow.set_tracking_uri(s.rank.mlflow_tracking_uri)
    mlflow.set_experiment("bi-encoder-finetune")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: v for k, v in cfg.__dict__.items() if k != "extra"})
        mlflow.log_param("implementation", "sentence-transformers MNRL")
        for step in range(1, steps + 1):
            batch = [
                examples[i] for i in order[(step - 1) * cfg.batch_size : step * cfg.batch_size]
            ]
            feats = [
                features([e.query for e in batch]),
                features([e.positive for e in batch]),
                features([e.negative for e in batch]),
            ]
            loss = loss_fn(feats, None)
            opt.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            sched.step()
            history.append({"step": step, "loss": loss.item(), "lr": sched.get_last_lr()[0]})
            mlflow.log_metrics({"loss": loss.item(), "lr": sched.get_last_lr()[0]}, step=step)
            if step % 20 == 0 or step == steps:
                print(f"step {step}/{steps} loss {loss.item():.4f}", flush=True)
        seconds = time.perf_counter() - t0
        stats = {
            "config": cfg.__dict__ | {"implementation": "sentence-transformers MNRL"},
            "n_examples": len(examples),
            "steps": steps,
            "train_seconds": round(seconds, 1),
            "pairs_per_second": round(steps * cfg.batch_size / seconds, 2),
            "trainable_params": sum(p.numel() for p in params),
            "total_params": sum(p.numel() for p in model.parameters()),
            "peak_rss_mb": peak_rss_mb(),
            "history": history,
        }
        mlflow.log_metrics({"train_seconds": seconds})
        print(json.dumps({k: v for k, v in stats.items() if k != "history"}, indent=1))
        if args.save:
            out = ROOT / "models" / "finetuned" / name
            out.mkdir(parents=True, exist_ok=True)
            # Plain HF layout (safetensors) so the evaluation loads it like the own-loop models.
            model[0].auto_model.save_pretrained(out, safe_serialization=True)
            model.tokenizer.save_pretrained(out)
            (out / "train_stats.json").write_text(json.dumps(stats, indent=1), "utf-8")
            print(f"saved -> {out}", flush=True)

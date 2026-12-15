"""Fine-tune the bi-encoder with the own training loop (phase 4). Local only (`embed` group).

Usage (test run, nothing saved):
  uv run --group embed python -u jobs/train_bi_encoder.py --source labels --variant full \
      --max-pairs 256 --batch-size 16
Add --save to write models/finetuned/<run name>/ (safetensors).
"""

import argparse
import json
import logging

import mlflow

from search.config import ROOT, get_settings
from search.db import connect_batch
from search.train.bi_encoder import TrainConfig, save, train
from search.train.data import build_examples

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("labels", "clicks"), default="labels")
    ap.add_argument("--variant", choices=("full", "freeze", "lora"), default="full")
    ap.add_argument("--max-pairs", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--no-ipw", action="store_true", help="clicks: unweighted")
    ap.add_argument(
        "--doc-max-tokens", type=int, default=64, help="training only; serving uses 128"
    )
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    cfg = TrainConfig(
        source=args.source,
        variant=args.variant,
        max_pairs=args.max_pairs,
        batch_size=args.batch_size,
        epochs=args.epochs,
        doc_max_tokens=args.doc_max_tokens,
        extra={"ipw": not args.no_ipw},
    )
    with connect_batch(s) as conn:
        conn.autocommit = True
        conn.execute("SET paradedb.planner_warnings = off")
        examples = build_examples(conn, s, cfg.source, cfg.max_pairs, cfg.seed, ipw=not args.no_ipw)
    print(f"{len(examples)} examples ({cfg.source})", flush=True)
    model_dir = s.embed.hf_dir / s.embed.bi_encoder.repo.split("/")[1]
    ipw_tag = "-noipw" if cfg.source == "clicks" and args.no_ipw else ""
    name = f"bi-{cfg.source}{ipw_tag}-{cfg.variant}-{cfg.max_pairs}"

    mlflow.set_tracking_uri(s.rank.mlflow_tracking_uri)
    mlflow.set_experiment("bi-encoder-finetune")
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: v for k, v in cfg.__dict__.items() if k != "extra"} | cfg.extra)
        enc, stats = train(examples, model_dir, cfg)
        for h in stats["history"]:
            mlflow.log_metrics({"loss": h["loss"], "lr": h["lr"]}, step=h["step"])
        mlflow.log_metrics(
            {
                "train_seconds": stats["train_seconds"],
                "pairs_per_second": stats["pairs_per_second"] or 0,
                "peak_rss_mb": stats["peak_rss_mb"] or 0,
            }
        )
    if args.save:
        out = ROOT / "models" / "finetuned" / name
        save(enc, out)
        (out / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n", "utf-8")
        print(f"saved -> {out}")
    summary = {k: v for k, v in stats.items() if k != "history"}
    losses = [h["loss"] for h in stats["history"]]
    summary["loss_first_last"] = [round(losses[0], 4), round(losses[-1], 4)] if losses else None
    print(json.dumps(summary, indent=2))

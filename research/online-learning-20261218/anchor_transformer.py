# -*- coding: utf-8 -*-
"""
P1 的离线神经锚点：用 model-lab 的 decoder-only Transformer 在同一语料上训练字符级小模型，
量出“离线神经 bpc vs 训练 FLOPs”参照点，与在线 n-gram 混合探针放到同一张图上。

数据与 P1 完全一致：model-lab/examples/foundation/pretraining.txt，前 80% 训练、后 20% 评估。
运行（在 model-lab 的 venv 里）：
  model-lab/.venv/Scripts/python.exe research/online-learning-20261218/anchor_transformer.py \
      --dim 64 --layers 2 --heads 4 --ctx 64 --epochs 3 --batch 64 --lr 0.002 \
      --out research/online-learning-20261218/anchor_raw.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import time

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from model_lab.character_tokenizer import CharacterTokenizer
from model_lab.cross_entropy import cross_entropy_loss
from model_lab.decoder_model import DecoderOnlyLanguageModel
from model_lab.text_dataset import TextSequenceDataset

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "model-lab" / "examples" / "foundation" / "pretraining.txt"
SPLIT_RATIO = 0.8
LN2 = math.log(2.0)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def eval_bpc(model, data, ctx, batch_size=128) -> float:
    """在给定 token 序列上算 next-token 交叉熵（bits/char）。"""
    model.eval()
    ds = TextSequenceDataset(data, ctx)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    total_nll = 0.0
    total_tok = 0
    with torch.no_grad():
        for x, y in dl:
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            n = y.numel()
            total_nll += loss.item() * n
            total_tok += n
    return total_nll / total_tok / LN2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "anchor_raw.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    raw = DATA.read_bytes()
    text = raw.decode("utf-8")
    tokenizer = CharacterTokenizer.from_text(text)
    ids = tokenizer.encode(text)
    split = int(len(text) * SPLIT_RATIO)
    train_ids, eval_ids = ids[:split], ids[split:]

    model = DecoderOnlyLanguageModel(
        vocab_size=tokenizer.vocab_size,
        max_sequence_length=args.ctx,
        embedding_dim=args.dim,
        num_heads=args.heads,
        num_layers=args.layers,
    )
    n_params = count_params(model)
    optimizer = AdamW(model.parameters(), lr=args.lr)

    train_ds = TextSequenceDataset(train_ids, args.ctx)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)

    log = []
    t_start = time.perf_counter()
    tokens_per_epoch = len(train_ds)  # 每个窗口贡献 ctx 个被预测 token
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_nll = 0.0
        total_tok = 0
        t0 = time.perf_counter()
        for x, y in train_dl:
            optimizer.zero_grad()
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            loss.backward()
            optimizer.step()
            n = y.numel()
            total_nll += loss.item() * n
            total_tok += n
        train_bpc = total_nll / total_tok / LN2
        log.append({"epoch": epoch, "train_bpc": round(train_bpc, 4),
                    "sec": round(time.perf_counter() - t0, 2)})
        print(f"epoch {epoch}: train_bpc={train_bpc:.4f} ({log[-1]['sec']}s)", flush=True)

    eval_bpc_value = eval_bpc(model, eval_ids, args.ctx)
    wall = time.perf_counter() - t_start

    # FLOPs 解析估计：训练约 6 * N * D（D 为被预测 token 总数）；评估约 2 * N * D_eval
    d_train = tokens_per_epoch * args.epochs
    d_eval = len(eval_ids) - args.ctx
    result = {
        "probe": "P1-anchor-offline-transformer",
        "date": "2026-12-18",
        "config": vars(args) | {"out": str(args.out)},
        "data": {"chars": len(text), "vocab": tokenizer.vocab_size,
                 "split_char": split, "sha256": hashlib.sha256(raw).hexdigest()},
        "params": n_params,
        "train_tokens_predicted": d_train,
        "eval_tokens_predicted": d_eval,
        "epochs": log,
        "eval_bpc": round(eval_bpc_value, 4),
        "train_flops_est": 6 * n_params * d_train,
        "eval_flops_est": 2 * n_params * d_eval,
        "wall_sec": round(wall, 2),
        "tokens_per_sec_train": int(d_train / max(wall, 1e-9)),
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ["params", "eval_bpc", "train_flops_est", "wall_sec", "tokens_per_sec_train"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()

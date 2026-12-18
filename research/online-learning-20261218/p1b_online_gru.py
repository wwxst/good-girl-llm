# -*- coding: utf-8 -*-
"""
P1b：在线神经学习器探针（路线决定 2026-12-18 的第一个针对性实验）

问题：字符级小 GRU 只在流式数据上做“每 64 字符一步”的在线 SGD（先预测、再更新），
      评估段 bpc 能否接近离线训练同模型？差距多大？

三种条件（同一语料、同一划分、同一模型结构）：
  1) online    : 从零开始，流式 prequential（每块先算 loss 再更新，评估段继续更新）
  2) offline   : 前 80% 用 AdamW 训练 3 轮，冻结后评估后 20%
  3) offline+online : 离线模型在评估段继续在线更新（prequential，即 TTT 式两阶段）

数据：model-lab/examples/foundation/pretraining.txt（前 80% 学习段，后 20% 评估段）
运行（model-lab 的 venv）：
  model-lab/.venv/Scripts/python.exe research/online-learning-20261218/p1b_online_gru.py
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from model_lab.character_tokenizer import CharacterTokenizer
from model_lab.cross_entropy import cross_entropy_loss
from model_lab.text_dataset import TextSequenceDataset

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "model-lab" / "examples" / "foundation" / "pretraining.txt"
SPLIT_RATIO = 0.8
CHUNK = 64
EMB = 32
HID = 64
OFFLINE_EPOCHS = 3
OFFLINE_BATCH = 64
OFFLINE_LR = 2e-3
ONLINE_LR_GRID = (1e-3, 3e-3, 1e-2)
LN2 = math.log(2.0)


class CharGRU(nn.Module):
    def __init__(self, vocab: int, emb: int = EMB, hid: int = HID) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        out, _ = self.gru(h)
        return self.head(out)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def online_stream(model, ids, split, lr, update=True, record_eval_chunks=False):
    """流式 prequential：逐块（CHUNK 字符）先算 loss，再决定是否更新。"""
    opt = AdamW(model.parameters(), lr=lr)
    n = ids.numel()
    train_bits = train_n = 0.0
    eval_bits = eval_n = 0.0
    chunks = {}
    chunk_n = {}
    eval_chunk = max(1, (n - split) // 5)
    model.train()
    for s in range(0, n - CHUNK, CHUNK):
        x = ids[s:s + CHUNK].unsqueeze(0)
        y = ids[s + 1:s + CHUNK + 1].unsqueeze(0)
        logits = model(x)
        loss = cross_entropy_loss(logits, y)
        bits = loss.item() / LN2 * CHUNK
        if s < split:
            train_bits += bits
            train_n += CHUNK
        else:
            eval_bits += bits
            eval_n += CHUNK
            if record_eval_chunks:
                ci = (s - split) // eval_chunk
                chunks[ci] = chunks.get(ci, 0.0) + bits
                chunk_n[ci] = chunk_n.get(ci, 0) + CHUNK
        if update:
            opt.zero_grad()
            loss.backward()
            opt.step()
    out = {"train_bpc": train_bits / max(train_n, 1), "eval_bpc": eval_bits / max(eval_n, 1),
           "eval_tokens": int(eval_n)}
    if record_eval_chunks:
        out["eval_bpc_chunks"] = {str(k): round(chunks[k] / chunk_n[k], 4) for k in sorted(chunks)}
    return out


def eval_frozen(model, ids, start, end):
    model.eval()
    bits = n = 0.0
    with torch.no_grad():
        for s in range(start, end - CHUNK, CHUNK):
            x = ids[s:s + CHUNK].unsqueeze(0)
            y = ids[s + 1:s + CHUNK + 1].unsqueeze(0)
            loss = cross_entropy_loss(model(x), y)
            bits += loss.item() / LN2 * CHUNK
            n += CHUNK
    return bits / max(n, 1)


def train_offline(model, train_ids, epochs, batch, lr, seed=0):
    torch.manual_seed(seed)
    opt = AdamW(model.parameters(), lr=lr)
    ds = TextSequenceDataset(train_ids, CHUNK)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=False)
    log = []
    for ep in range(1, epochs + 1):
        model.train()
        nll = tot = 0.0
        t0 = time.perf_counter()
        for x, y in dl:
            opt.zero_grad()
            loss = cross_entropy_loss(model(x), y)
            loss.backward()
            opt.step()
            nll += loss.item() * y.numel()
            tot += y.numel()
        log.append({"epoch": ep, "train_bpc": round(nll / tot / LN2, 4),
                    "sec": round(time.perf_counter() - t0, 2)})
    return log


def main() -> None:
    torch.set_num_threads(16)
    raw = DATA.read_bytes()
    text = raw.decode("utf-8")
    tok = CharacterTokenizer.from_text(text)
    ids = tok.encode(text)
    split = int(ids.numel() * SPLIT_RATIO)
    V = tok.vocab_size

    # ---- 1) 在线从零：lr 只在前 80% 学习段上选 ----
    sweep = []
    best = None
    for lr in ONLINE_LR_GRID:
        torch.manual_seed(0)
        m = CharGRU(V)
        r = online_stream(m, ids, split, lr, update=True)
        sweep.append({"lr": lr, "train_bpc": round(r["train_bpc"], 4),
                      "eval_bpc": round(r["eval_bpc"], 4)})
        if best is None or r["train_bpc"] < best[0]:
            best = (r["train_bpc"], lr)
    best_lr = best[1]

    torch.manual_seed(0)
    m_online = CharGRU(V)
    n_params = count_params(m_online)
    t0 = time.perf_counter()
    online = online_stream(m_online, ids, split, best_lr, update=True, record_eval_chunks=True)
    sec_online = time.perf_counter() - t0

    # ---- 2) 离线训练 3 轮后冻结 ----
    torch.manual_seed(0)
    m_off = CharGRU(V)
    t0 = time.perf_counter()
    off_log = train_offline(m_off, ids[:split], OFFLINE_EPOCHS, OFFLINE_BATCH, OFFLINE_LR)
    sec_off_train = time.perf_counter() - t0
    off_eval = eval_frozen(m_off, ids, split, ids.numel())

    # ---- 3) 离线 + 在线适应（TTT 式两阶段）----
    m_adapt = CharGRU(V)
    m_adapt.load_state_dict(m_off.state_dict())
    t0 = time.perf_counter()
    adapt = online_stream(m_adapt, ids, split, best_lr, update=True)
    sec_adapt = time.perf_counter() - t0

    flops_per_tok_train = 6 * n_params
    flops_per_tok_eval = 2 * n_params
    result = {
        "probe": "P1b-online-neural-gru",
        "date": "2026-12-18",
        "data": {"chars": int(ids.numel()), "vocab": V, "split": split,
                 "sha256": hashlib.sha256(raw).hexdigest()},
        "config": {"chunk": CHUNK, "emb": EMB, "hidden": HID, "params": n_params,
                   "online_lr_grid": list(ONLINE_LR_GRID), "online_lr": best_lr,
                   "offline_epochs": OFFLINE_EPOCHS, "offline_lr": OFFLINE_LR},
        "online_lr_sweep_train_slice": sweep,
        "online": {**online, "flops_train_est": int(flops_per_tok_train * ids.numel()),
                   "wall_sec": round(sec_online, 2)},
        "offline": {"epochs": off_log, "eval_bpc": round(off_eval, 4),
                    "flops_train_est": int(flops_per_tok_train * split * OFFLINE_EPOCHS),
                    "wall_sec_train": round(sec_off_train, 2)},
        "offline_plus_online": {**adapt, "flops_train_est": int(flops_per_tok_train * (split * OFFLINE_EPOCHS + (ids.numel() - split))),
                                 "wall_sec": round(sec_adapt, 2)},
        "flops_per_token": {"train": flops_per_tok_train, "eval": flops_per_tok_eval},
    }
    out = HERE / "p1b_raw.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "params": n_params, "online_lr": best_lr,
        "online_eval_bpc": round(online["eval_bpc"], 4),
        "offline_eval_bpc": round(off_eval, 4),
        "offline_plus_online_eval_bpc": round(adapt["eval_bpc"], 4),
        "online_train_bpc": round(online["train_bpc"], 4),
        "sec_online": round(sec_online, 1), "sec_offline": round(sec_off_train, 1),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

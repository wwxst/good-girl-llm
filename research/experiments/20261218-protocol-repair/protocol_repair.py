# -*- coding: utf-8 -*-
"""P0 protocol repair experiment (pre-registered in PROTOCOL.md).

Fixes:
  - same-distribution paragraph split train/val/test (plus topic-shift stress split)
  - offline training uses non-overlapping chunks and counts actual processed chars
  - online_stream has explicit start / chunk set; offline+online only adapts on test chunks
  - matched total FLOPs across offline, offline+online, pure online; n-gram reference
  - 3 seeds, 3 scales; hyperparameters selected on validation only.

Run from repo root using model-lab venv:
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261218-protocol-repair/protocol_repair.py
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
import random
import time
from copy import deepcopy

import torch
import torch.nn as nn
from torch.optim import AdamW

from model_lab.character_tokenizer import CharacterTokenizer
from model_lab.cross_entropy import cross_entropy_loss

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "model-lab" / "examples" / "foundation" / "pretraining.txt"
OUT = HERE / "raw.json"

CHUNK = 64
BATCH = 32
SPLIT_SEED = 20261218
SEEDS = (0, 1, 2)
SCALES = {"small": (16, 24), "medium": (24, 64), "large": (32, 128)}
MULTS = (1, 2, 4, 8, 16)
OFFLINE_LR_GRID = (1e-3, 2e-3, 4e-3)
ADAPT_LR_GRID = (1e-3, 3e-3, 1e-2)
ONLINE_LR_GRID = (3e-3, 1e-2, 3e-2)
LN2 = math.log(2.0)

NG_ORDERS = (1, 2, 3, 4, 5)
NG_ALPHA_GRID = (8.0, 16.0, 32.0, 64.0)
NG_ETA_GRID = (0.02, 0.05, 0.1)
NG_ONLINE_FLOPS = 13 * len(NG_ORDERS) + 10  # 75
NG_FROZEN_FLOPS = 6 * len(NG_ORDERS) + 10  # 40


class CharGRU(nn.Module):
    def __init__(self, vocab: int, emb: int, hid: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.gru = nn.GRU(emb, hid, batch_first=True)
        self.head = nn.Linear(hid, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        out, _ = self.gru(h)
        return self.head(out)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_model(vocab: int, scale: str, seed: int) -> CharGRU:
    emb, hid = SCALES[scale]
    torch.manual_seed(seed)
    return CharGRU(vocab, emb, hid)


def build_chunks(ids: torch.Tensor, chunk: int = CHUNK):
    n = (ids.numel() - 1) // chunk
    xs = torch.stack([ids[i * chunk : i * chunk + chunk] for i in range(n)])
    ys = torch.stack([ids[i * chunk + 1 : i * chunk + chunk + 1] for i in range(n)])
    return xs, ys


def split_paragraphs(text: str):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    rng = random.Random(SPLIT_SEED)
    idx = list(range(len(paras)))
    rng.shuffle(idx)
    n = len(paras)
    a, b = int(n * 0.70), int(n * 0.85)
    tr = "\n\n".join(paras[i] for i in idx[:a])
    va = "\n\n".join(paras[i] for i in idx[a:b])
    te = "\n\n".join(paras[i] for i in idx[b:])
    return {"train": tr, "val": va, "test": te}, len(paras)


# ---------------- neural routines ----------------

def train_offline(
    model: CharGRU,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    budget_chars: int,
    lr: float,
    seed: int,
) -> dict:
    """Train on shuffled non-overlapping chunks until budget_chars targets processed."""
    opt = AdamW(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(9000 + seed)
    processed = 0
    steps = 0
    epochs = 0
    model.train()
    n = train_x.shape[0]
    while processed < budget_chars:
        perm = torch.randperm(n, generator=gen)
        epochs += 1
        for b0 in range(0, n, BATCH):
            idx = perm[b0 : b0 + BATCH]
            if idx.numel() == 0:
                break
            x, y = train_x[idx], train_y[idx]
            opt.zero_grad()
            loss = cross_entropy_loss(model(x), y)
            loss.backward()
            opt.step()
            tok = int(y.numel())
            processed += tok
            steps += 1
            if processed >= budget_chars:
                break
    return {"processed_chars": processed, "steps": steps, "epochs": epochs}


@torch.no_grad()
def eval_frozen(model: CharGRU, x: torch.Tensor, y: torch.Tensor) -> dict:
    model.eval()
    total_bits = 0.0
    total = 0
    for b0 in range(0, x.shape[0], 64):
        xb, yb = x[b0 : b0 + 64], y[b0 : b0 + 64]
        loss = cross_entropy_loss(model(xb), yb)
        total_bits += loss.item() * yb.numel() / LN2
        total += int(yb.numel())
    return {"bpc": total_bits / total, "chars": total}


def online_stream_gru(
    model: CharGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    inner_steps: int,
) -> dict:
    """Prequential stream: pre-update loss is scored, then inner_steps SGD steps."""
    opt = AdamW(model.parameters(), lr=lr)
    total_bits = 0.0
    total = 0
    model.train()
    for i in range(x.shape[0]):
        xb = x[i : i + 1]
        yb = y[i : i + 1]
        for step in range(inner_steps):
            logits = model(xb)
            loss = cross_entropy_loss(logits, yb)
            if step == 0:
                total_bits += loss.item() * yb.numel() / LN2
                total += int(yb.numel())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"bpc": total_bits / total, "chars": total, "inner_steps": inner_steps}


# ---------------- n-gram routine (P1 method, reset stream contexts per split) ----------------

class OnlineNgramMixer:
    def __init__(self, vocab_size: int, alpha: float, eta: float):
        self.V = vocab_size
        self.alpha = alpha
        self.eta = eta
        self.K = len(NG_ORDERS)
        self.tables = [dict() for _ in NG_ORDERS]
        self.totals = [dict() for _ in NG_ORDERS]
        self.logw = [0.0] * self.K

    def weights(self):
        m = max(self.logw)
        ex = [math.exp(x - m) for x in self.logw]
        s = sum(ex)
        return [v / s for v in ex]

    def step(self, text: str, t: int, update: bool) -> float:
        c = text[t]
        p = 1.0 / self.V
        ps = []
        ctxs = []
        for i, k in enumerate(NG_ORDERS):
            ctx = text[t - k : t] if k <= t else None
            ctxs.append(ctx)
            if ctx is not None:
                d = self.tables[i].get(ctx)
                if d is None:
                    cnt, tot = 0, 0
                else:
                    cnt = d.get(c, 0)
                    tot = self.totals[i][ctx]
                p = (cnt + self.alpha * p) / (tot + self.alpha)
            ps.append(p)
        w = self.weights()
        p_mix = sum(wi * pi for wi, pi in zip(w, ps))
        if update:
            for i in range(self.K):
                self.logw[i] += self.eta * (ps[i] / p_mix)
            m = max(self.logw)
            for i in range(self.K):
                self.logw[i] -= m
            for i, k in enumerate(NG_ORDERS):
                ctx = ctxs[i]
                if ctx is not None:
                    d = self.tables[i].get(ctx)
                    if d is None:
                        d = {}
                        self.tables[i][ctx] = d
                        self.totals[i][ctx] = 0
                    d[c] = d.get(c, 0) + 1
                    self.totals[i][ctx] += 1
        return -math.log2(p_mix)

    def run_stream(self, text: str, update: bool) -> dict:
        bits = 0.0
        n = 0
        for t in range(self.K, len(text)):
            bits += self.step(text, t, update)
            n += 1
        return {"bpc": bits / n, "chars": n}


def ngram_validate_and_test(train_text: str, val_text: str, test_text: str, vocab: int) -> dict:
    sweep = []
    best = None
    for alpha in NG_ALPHA_GRID:
        for eta in NG_ETA_GRID:
            m = OnlineNgramMixer(vocab, alpha, eta)
            m.run_stream(train_text, update=True)
            vr = m.run_stream(val_text, update=True)
            sweep.append({"alpha": alpha, "eta": eta, "val_bpc": round(vr["bpc"], 5)})
            if best is None or vr["bpc"] < best[0]:
                best = (vr["bpc"], alpha, eta)
    val_bpc, alpha, eta = best
    train_chars = len(train_text) - len(NG_ORDERS)
    test_chars = len(test_text) - len(NG_ORDERS)
    # online: fresh mixer trains on train stream then adapts on test stream
    m_on = OnlineNgramMixer(vocab, alpha, eta)
    m_on.run_stream(train_text, update=True)
    on = m_on.run_stream(test_text, update=True)
    # frozen: fresh mixer trains on train stream then frozen on test stream
    m_fr = OnlineNgramMixer(vocab, alpha, eta)
    m_fr.run_stream(train_text, update=True)
    fr = m_fr.run_stream(test_text, update=False)
    return {
        "selected": {"alpha": alpha, "eta": eta, "val_bpc": val_bpc},
        "sweep": sweep,
        "online": {
            "test_bpc": on["bpc"],
            "test_chars": on["chars"],
            "total_flops": (train_chars + test_chars) * NG_ONLINE_FLOPS,
        },
        "frozen": {
            "test_bpc": fr["bpc"],
            "test_chars": fr["chars"],
            "total_flops": train_chars * NG_ONLINE_FLOPS + test_chars * NG_FROZEN_FLOPS,
        },
        "flops_per_char_online": NG_ONLINE_FLOPS,
        "flops_per_char_frozen_eval": NG_FROZEN_FLOPS,
    }


# ---------------- main experiment orchestration ----------------

def select_offline_lr(scale: str, budget_chars: int, train_x, train_y, val_x, val_y, vocab: int):
    sweep = []
    best = None
    for lr in OFFLINE_LR_GRID:
        m = make_model(vocab, scale, 0)
        tr = train_offline(m, train_x, train_y, budget_chars, lr, seed=0)
        ev = eval_frozen(m, val_x, val_y)
        sweep.append({"lr": lr, "val_bpc": round(ev["bpc"], 5), "processed_chars": tr["processed_chars"]})
        if best is None or ev["bpc"] < best[0]:
            best = (ev["bpc"], lr, ev["bpc"])
    return {"lr": best[1], "val_bpc": best[2], "sweep": sweep}


def main() -> None:
    torch.set_num_threads(16)
    t_start = time.perf_counter()
    raw_bytes = DATA.read_bytes()
    text = raw_bytes.decode("utf-8")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    tok_full = CharacterTokenizer.from_text(text)
    V = tok_full.vocab_size

    print(f"[data] chars={len(text)} vocab={V} sha256={sha256[:16]}...", flush=True)

    # ---------- same-distribution split ----------
    parts, n_paras = split_paragraphs(text)
    # encode with the shared full-file tokenizer
    enc = {k: tok_full.encode(v) for k, v in parts.items()}
    xtr, ytr = build_chunks(enc["train"])
    xva, yva = build_chunks(enc["val"])
    xte, yte = build_chunks(enc["test"])
    T = int(yte.numel())
    train_chars_epoch = int(ytr.numel())
    print(
        f"[same split] paras={n_paras} train_chunks={xtr.shape[0]} val_chunks={xva.shape[0]} "
        f"test_chunks={xte.shape[0]} T={T}",
        flush=True,
    )

    result: dict = {
        "experiment": "20261218-protocol-repair",
        "date": "2026-12-18",
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
        },
        "data": {
            "path": "model-lab/examples/foundation/pretraining.txt",
            "sha256": sha256,
            "bytes": len(raw_bytes),
            "chars": len(text),
            "vocab": V,
            "paragraphs": n_paras,
            "split_seed": SPLIT_SEED,
        },
        "config": {
            "chunk": CHUNK,
            "batch": BATCH,
            "seeds": list(SEEDS),
            "scales": {k: {"emb": v[0], "hid": v[1]} for k, v in SCALES.items()},
            "mults": list(MULTS),
            "offline_lr_grid": list(OFFLINE_LR_GRID),
            "adapt_lr_grid": list(ADAPT_LR_GRID),
            "online_lr_grid": list(ONLINE_LR_GRID),
            "ng_alpha_grid": list(NG_ALPHA_GRID),
            "ng_eta_grid": list(NG_ETA_GRID),
            "flops_rule": "train/online 6N per char; frozen eval 2N per char; ngram 75 update / 40 frozen eval",
        },
        "same_distribution": {
            "split_chars": {k: len(v) for k, v in parts.items()},
            "train_chars_epoch": train_chars_epoch,
            "val_chars": int(yva.numel()),
            "test_chars": T,
            "uniform_bpc": math.log2(V),
            "ngram": ngram_validate_and_test(parts["train"], parts["val"], parts["test"], V),
            "scales": {},
        },
        "topic_shift": {},
    }
    print("[same split] ngram done", flush=True)

    # selections reused for topic-shift stress test (selected on same-distribution validation)
    selected_offline: dict = {}
    selected_adapt: dict = {}
    selected_online: dict = {}

    for scale in SCALES:
        params = None
        sres = {
            "params": None,
            "offline": {},
            "offline_plus_online": {},
            "pure_online": {},
        }
        # parameter count probe
        probe = make_model(V, scale, 0)
        params = count_params(probe)
        sres["params"] = params
        print(f"\n[scale={scale}] params={params}", flush=True)

        # ---- offline across budgets ----
        for M in MULTS:
            budget = M * T
            sel = select_offline_lr(scale, budget, xtr, ytr, xva, yva, V)
            selected_offline[(scale, M)] = sel
            runs = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                tr = train_offline(m, xtr, ytr, budget, sel["lr"], seed=seed)
                ev = eval_frozen(m, xte, yte)
                flops = 6 * params * tr["processed_chars"] + 2 * params * ev["chars"]
                runs.append(
                    {
                        "seed": seed,
                        "lr": sel["lr"],
                        "train": tr,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            bpc_mean = sum(r["test_bpc"] for r in runs) / len(runs)
            sres["offline"][str(M)] = {
                "val_selection": sel,
                "target_train_chars": budget,
                "runs": runs,
                "mean_test_bpc": round(bpc_mean, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs) / len(runs)),
            }
            print(
                f"  offline M={M:2d} lr={sel['lr']:.0e} val={sel['val_bpc']:.4f} "
                f"test={bpc_mean:.4f} sec={sum(r['wall_sec'] for r in runs):.1f}",
                flush=True,
            )

        # ---- offline + online (k=1) for M>=2 ----
        for M in MULTS:
            if M < 2:
                continue
            pre_budget = (M - 1) * T
            sel_off = select_offline_lr(scale, pre_budget, xtr, ytr, xva, yva, V)
            # seed0 pretrained model for validation-based adapt-lr selection
            m0 = make_model(V, scale, 0)
            tr0 = train_offline(m0, xtr, ytr, pre_budget, sel_off["lr"], seed=0)
            base_sd = {k: v.detach().clone() for k, v in m0.state_dict().items()}
            adapt_sweep = []
            best = None
            for alr in ADAPT_LR_GRID:
                mc = make_model(V, scale, 0)
                mc.load_state_dict(base_sd)
                ev = online_stream_gru(mc, xva, yva, alr, inner_steps=1)
                adapt_sweep.append({"lr": alr, "val_bpc": round(ev["bpc"], 5)})
                if best is None or ev["bpc"] < best[0]:
                    best = (ev["bpc"], alr)
            sel_adapt = {"lr": best[1], "val_bpc": best[0], "sweep": adapt_sweep}
            selected_adapt[(scale, M)] = sel_adapt
            runs = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                tr = train_offline(m, xtr, ytr, pre_budget, sel_off["lr"], seed=seed)
                ev = online_stream_gru(m, xte, yte, sel_adapt["lr"], inner_steps=1)
                online_chars = int(yte.numel())  # exactly test stream once; no train replay
                flops = 6 * params * (tr["processed_chars"] + online_chars)
                runs.append(
                    {
                        "seed": seed,
                        "offline_lr": sel_off["lr"],
                        "adapt_lr": sel_adapt["lr"],
                        "train": tr,
                        "online_chars_processed": online_chars,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            bpc_mean = sum(r["test_bpc"] for r in runs) / len(runs)
            sres["offline_plus_online"][str(M)] = {
                "offline_val_selection": sel_off,
                "target_pretrain_chars": pre_budget,
                "adapt_selection": sel_adapt,
                "runs": runs,
                "mean_test_bpc": round(bpc_mean, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs) / len(runs)),
            }
            print(
                f"  offline+online M={M:2d} off_lr={sel_off['lr']:.0e} adapt_lr={sel_adapt['lr']:.0e} "
                f"test={bpc_mean:.4f} sec={sum(r['wall_sec'] for r in runs):.1f}",
                flush=True,
            )

        # ---- pure online across budgets (k = M inner steps per chunk) ----
        for M in MULTS:
            # tune lr on val stream from random init (seed 0)
            sweep = []
            best = None
            for lr in ONLINE_LR_GRID:
                m = make_model(V, scale, 0)
                ev = online_stream_gru(m, xva, yva, lr, inner_steps=M)
                sweep.append({"lr": lr, "val_bpc": round(ev["bpc"], 5)})
                if best is None or ev["bpc"] < best[0]:
                    best = (ev["bpc"], lr)
            sel_on = {"lr": best[1], "val_bpc": best[0], "sweep": sweep}
            selected_online[(scale, M)] = sel_on
            runs = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                ev = online_stream_gru(m, xte, yte, sel_on["lr"], inner_steps=M)
                flops = 6 * params * int(yte.numel()) * M
                runs.append(
                    {
                        "seed": seed,
                        "lr": sel_on["lr"],
                        "inner_steps": M,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            bpc_mean = sum(r["test_bpc"] for r in runs) / len(runs)
            sres["pure_online"][str(M)] = {
                "val_selection": sel_on,
                "runs": runs,
                "mean_test_bpc": round(bpc_mean, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs) / len(runs)),
            }
            print(
                f"  pure-online M={M:2d} lr={sel_on['lr']:.0e} val={sel_on['val_bpc']:.4f} "
                f"test={bpc_mean:.4f} sec={sum(r['wall_sec'] for r in runs):.1f}",
                flush=True,
            )

        result["same_distribution"]["scales"][scale] = sres

    # ---------- topic-shift stress split (secondary) ----------
    # Reuse hyperparameters selected on the same-distribution validation split.
    raw_text = text
    split_at = int(len(raw_text) * 0.8)
    tr_text = raw_text[:split_at]
    te_text = raw_text[split_at:]
    tr_ids = tok_full.encode(tr_text)
    te_ids = tok_full.encode(te_text)
    xtr_s, ytr_s = build_chunks(tr_ids)
    xte_s, yte_s = build_chunks(te_ids)
    Ts = int(yte_s.numel())
    stress = {
        "split_chars": {"train": len(tr_text), "test": len(te_text)},
        "train_chunks": int(xtr_s.shape[0]),
        "test_chunks": int(xte_s.shape[0]),
        "test_chars": Ts,
        "ngram": ngram_validate_and_test_using_selected(
            tr_text, te_text, V, result["same_distribution"]["ngram"]["selected"]
        ),
        "scales": {},
    }
    print("\n[topic-shift] starting", flush=True)
    for scale in ("medium",):
        params = count_params(make_model(V, scale, 0))
        sres = {"params": params, "offline": {}, "offline_plus_online": {}, "pure_online": {}}
        for M in (2, 4, 8, 16):
            # offline
            sel = selected_offline[(scale, M)]
            runs = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                tr = train_offline(m, xtr_s, ytr_s, M * Ts, sel["lr"], seed=seed)
                ev = eval_frozen(m, xte_s, yte_s)
                flops = 6 * params * tr["processed_chars"] + 2 * params * ev["chars"]
                runs.append(
                    {
                        "seed": seed,
                        "lr": sel["lr"],
                        "train": tr,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            sres["offline"][str(M)] = {
                "runs": runs,
                "mean_test_bpc": round(sum(r["test_bpc"] for r in runs) / 3, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs) / 3),
            }
            # offline+online
            stress_same = result["same_distribution"]["scales"][scale]
            sel_off = stress_same["offline_plus_online"][str(M)]["offline_val_selection"]
            sel_ad = stress_same["offline_plus_online"][str(M)]["adapt_selection"]
            runs2 = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                tr = train_offline(m, xtr_s, ytr_s, (M - 1) * Ts, sel_off["lr"], seed=seed)
                ev = online_stream_gru(m, xte_s, yte_s, sel_ad["lr"], inner_steps=1)
                flops = 6 * params * (tr["processed_chars"] + int(yte_s.numel()))
                runs2.append(
                    {
                        "seed": seed,
                        "offline_lr": sel_off["lr"],
                        "adapt_lr": sel_ad["lr"],
                        "train": tr,
                        "online_chars_processed": int(yte_s.numel()),
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            sres["offline_plus_online"][str(M)] = {
                "runs": runs2,
                "mean_test_bpc": round(sum(r["test_bpc"] for r in runs2) / 3, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs2) / 3),
            }
            # pure online (reuse lr selected for scale/M on same-dist; k=M)
            sel_on = selected_online[(scale, M)]
            runs3 = []
            for seed in SEEDS:
                m = make_model(V, scale, seed)
                t0 = time.perf_counter()
                ev = online_stream_gru(m, xte_s, yte_s, sel_on["lr"], inner_steps=M)
                flops = 6 * params * int(yte_s.numel()) * M
                runs3.append(
                    {
                        "seed": seed,
                        "lr": sel_on["lr"],
                        "inner_steps": M,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(time.perf_counter() - t0, 2),
                    }
                )
            sres["pure_online"][str(M)] = {
                "runs": runs3,
                "mean_test_bpc": round(sum(r["test_bpc"] for r in runs3) / 3, 5),
                "mean_total_flops": int(sum(r["total_flops"] for r in runs3) / 3),
            }
            print(
                f"  [shift] M={M:2d} offline={sres['offline'][str(M)]['mean_test_bpc']:.4f} "
                f"off+on={sres['offline_plus_online'][str(M)]['mean_test_bpc']:.4f} "
                f"online={sres['pure_online'][str(M)]['mean_test_bpc']:.4f}",
                flush=True,
            )
        stress["scales"][scale] = sres
    result["topic_shift"] = stress
    result["wall_sec_total"] = round(time.perf_counter() - t_start, 1)

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] wrote {OUT} wall={result['wall_sec_total']}s", flush=True)


def ngram_validate_and_test_using_selected(train_text: str, test_text: str, vocab: int, selected: dict) -> dict:
    alpha, eta = selected["alpha"], selected["eta"]
    train_chars = len(train_text) - len(NG_ORDERS)
    test_chars = len(test_text) - len(NG_ORDERS)
    m_on = OnlineNgramMixer(vocab, alpha, eta)
    m_on.run_stream(train_text, update=True)
    on = m_on.run_stream(test_text, update=True)
    m_fr = OnlineNgramMixer(vocab, alpha, eta)
    m_fr.run_stream(train_text, update=True)
    fr = m_fr.run_stream(test_text, update=False)
    return {
        "selected": {"alpha": alpha, "eta": eta},
        "online": {
            "test_bpc": on["bpc"],
            "test_chars": on["chars"],
            "total_flops": (train_chars + test_chars) * NG_ONLINE_FLOPS,
        },
        "frozen": {
            "test_bpc": fr["bpc"],
            "test_chars": fr["chars"],
            "total_flops": train_chars * NG_ONLINE_FLOPS + test_chars * NG_FROZEN_FLOPS,
        },
    }


if __name__ == "__main__":
    main()

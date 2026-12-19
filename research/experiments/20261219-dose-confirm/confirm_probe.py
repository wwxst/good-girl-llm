# -*- coding: utf-8 -*-
"""P0d dose-normalization confirmation probe (pre-registered in PROTOCOL.md).

Question: on a fresh split (split_seed=20261220) and 3 scales (small/medium/large),
does P0c's absolute recovery under lr dose normalization survive when each
(scale, schedule, M) gets its own LR tuned on the validation stream?

Arms:
  - fixed: constant lr=3e-3 (P0/P0b/P0c baseline) on new test stream; also 2 legacy gates.
  - const: constant lr in LR_GRID, selected on new val stream (seed 0).
  - cos:   peak lr in LR_GRID, cosine 1 -> 0.1 over stream, selected on val (seed 0).
Same-split anchors: Offline (P0 train_offline) and n-gram (P0 OnlineNgramMixer).
All test runs use seeds 0/1/2; the selected lr* is fixed across test seeds.

Run from repo root using model-lab venv:
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261219-dose-confirm/confirm_probe.py
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
import random
import time

import torch
import torch.nn as nn
from torch.optim import AdamW

from model_lab.character_tokenizer import CharacterTokenizer
from model_lab.cross_entropy import cross_entropy_loss

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "model-lab" / "examples" / "foundation" / "pretraining.txt"
OUT = HERE / "raw.json"
CHECKPOINT = HERE / "checkpoint.json"

CHUNK = 64
BATCH = 32
SPLIT_SEED = 20261220
LEGACY_SPLIT_SEED = 20261218
SEEDS = (0, 1, 2)
SCALES = {"small": (16, 24), "medium": (24, 64), "large": (32, 128)}
MULTS = (4, 16)
LR_GRID = (3e-4, 7.5e-4, 1.5e-3, 3e-3, 6e-3, 1e-2)
SCHEDULES = ("const", "cos")
FIXED_LR = 3e-3
LR0_REF = 3e-3
M_REF = 4
OFFLINE_LR_GRID = (1e-3, 2e-3, 4e-3)
GATE1 = {"name": "G1", "scale": "medium", "M": 4, "lr": 3e-3, "ref": 8.8855}
GATE2 = {"name": "G2", "scale": "medium", "M": 16, "lr": 7.5e-4, "ref": 8.7177}
GATE_TOL = 0.005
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


def split_paragraphs(text: str, split_seed: int):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    rng = random.Random(split_seed)
    idx = list(range(len(paras)))
    rng.shuffle(idx)
    n = len(paras)
    a, b = int(n * 0.70), int(n * 0.85)
    tr = "\n\n".join(paras[i] for i in idx[:a])
    va = "\n\n".join(paras[i] for i in idx[a:b])
    te = "\n\n".join(paras[i] for i in idx[b:])
    return {"train": tr, "val": va, "test": te}, len(paras)


def cosine_factor(step: int, total_steps: int) -> float:
    frac = step / (total_steps - 1) if total_steps > 1 else 0.0
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))


def run_online_stream(
    model: CharGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    schedule: str,
    lr: float,
    inner_steps: int,
) -> dict:
    """Prequential stream: block-i loss is scored before its step-0 update."""
    opt = AdamW(model.parameters(), lr=lr)
    n_chunks = int(x.shape[0])
    total_steps = n_chunks * inner_steps
    total_bits = 0.0
    total = 0
    model.train()

    lr_sum = 0.0
    lr_peak = 0.0
    lr_first = None
    lr_last = 0.0
    global_step = 0

    for i in range(n_chunks):
        cur_x = x[i : i + 1]
        cur_y = y[i : i + 1]
        for step in range(inner_steps):
            if schedule == "const":
                cur_lr = lr
            elif schedule == "cos":
                cur_lr = lr * cosine_factor(global_step, total_steps)
            else:
                raise ValueError(f"unknown schedule: {schedule}")

            for group in opt.param_groups:
                group["lr"] = cur_lr

            if lr_first is None:
                lr_first = cur_lr
            lr_sum += cur_lr
            lr_peak = max(lr_peak, cur_lr)
            lr_last = cur_lr

            logits = model(cur_x)
            loss = cross_entropy_loss(logits, cur_y)
            if step == 0:
                total_bits += loss.item() * cur_y.numel() / LN2
                total += int(cur_y.numel())

            opt.zero_grad()
            loss.backward()
            opt.step()
            global_step += 1

    return {
        "bpc": total_bits / total,
        "chars": total,
        "gradient_steps": global_step,
        "lr_start": lr_first,
        "lr_end": lr_last,
        "lr_peak": lr_peak,
        "total_lr_dose": lr_sum,
        "mean_lr": lr_sum / total_steps,
    }


# ---------------- offline routine (copied from P0 protocol_repair.py) ----------------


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


# ---------------- n-gram routine (copied from P0 protocol_repair.py) ----------------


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
    m_on = OnlineNgramMixer(vocab, alpha, eta)
    m_on.run_stream(train_text, update=True)
    on = m_on.run_stream(test_text, update=True)
    m_fr = OnlineNgramMixer(vocab, alpha, eta)
    m_fr.run_stream(train_text, update=True)
    fr = m_fr.run_stream(test_text, update=False)
    return {
        "selected": {"alpha": alpha, "eta": eta, "val_bpc": round(val_bpc, 5)},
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


def split_stats(parts: dict, chunks: dict) -> dict:
    return {
        "chars": {k: len(v) for k, v in parts.items()},
        "text_sha256": {
            k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in parts.items()
        },
        "chunks": {k: int(chunks[k][0].shape[0]) for k in ("train", "val", "test")},
        "target_chars": {
            "train": int(chunks["train"][1].numel()),
            "val": int(chunks["val"][1].numel()),
            "test": int(chunks["test"][1].numel()),
        },
    }


def main() -> None:
    torch.set_num_threads(16)
    t_start = time.perf_counter()
    raw_bytes = DATA.read_bytes()
    text = raw_bytes.decode("utf-8")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    tok_full = CharacterTokenizer.from_text(text)
    V = tok_full.vocab_size
    print(f"[data] chars={len(text)} vocab={V} sha256={sha256[:16]}...", flush=True)

    # new split (primary) and legacy split (gates only)
    parts_new, n_paras = split_paragraphs(text, SPLIT_SEED)
    parts_old, _ = split_paragraphs(text, LEGACY_SPLIT_SEED)
    enc_new = {k: tok_full.encode(v) for k, v in parts_new.items()}
    enc_old = {k: tok_full.encode(v) for k, v in parts_old.items()}
    xtr_n, ytr_n = build_chunks(enc_new["train"])
    xva_n, yva_n = build_chunks(enc_new["val"])
    xte_n, yte_n = build_chunks(enc_new["test"])
    xte_old, yte_old = build_chunks(enc_old["test"])
    chunks_new = {"train": (xtr_n, ytr_n), "val": (xva_n, yva_n), "test": (xte_n, yte_n)}
    stats_new = split_stats(parts_new, chunks_new)
    stats_old = {
        "chars": {k: len(v) for k, v in parts_old.items()},
        "chunks": {
            "train": int(build_chunks(enc_old["train"])[0].shape[0]),
            "val": int(build_chunks(enc_old["val"])[0].shape[0]),
            "test": int(xte_old.shape[0]),
        },
        "target_chars": {
            "train": int(build_chunks(enc_old["train"])[1].numel()),
            "val": int(build_chunks(enc_old["val"])[1].numel()),
            "test": int(yte_old.numel()),
        },
    }
    T_TEST = int(yte_n.numel())
    T_VAL = int(yva_n.numel())
    n_chunks_new = int(xte_n.shape[0])
    n_chunks_val = int(xva_n.shape[0])
    print(
        f"[split new {SPLIT_SEED}] chars={stats_new['chars']} chunks={stats_new['chunks']} "
        f"target={stats_new['target_chars']}",
        flush=True,
    )
    print(
        f"[split legacy {LEGACY_SPLIT_SEED}] chars={stats_old['chars']} chunks={stats_old['chunks']} "
        f"target={stats_old['target_chars']}",
        flush=True,
    )

    params_map = {sc: count_params(make_model(V, sc, 0)) for sc in SCALES}
    config = {
        "split_seed": SPLIT_SEED,
        "legacy_split_seed": LEGACY_SPLIT_SEED,
        "chunk": CHUNK,
        "batch_offline": BATCH,
        "threads": torch.get_num_threads(),
        "seeds": list(SEEDS),
        "scales": {k: {"emb": v[0], "hid": v[1], "params": params_map[k]} for k, v in SCALES.items()},
        "mults": list(MULTS),
        "lr_grid": list(LR_GRID),
        "schedules": list(SCHEDULES),
        "fixed_lr": FIXED_LR,
        "lr0_ref": LR0_REF,
        "m_ref": M_REF,
        "schedule_formula": {
            "const": "lr_s = lr",
            "cos": "lr_s = lr * (0.1 + 0.9*0.5*(1+cos(pi*s/(S-1))))",
        },
        "selection_rule": (
            "for each (scale, schedule, M): argmin val_bpc over lr_grid on split_seed=20261220 "
            "val stream with seed=0; exact tie -> smaller lr; selected lr* fixed for test seeds 0/1/2"
        ),
        "offline_lr_grid": list(OFFLINE_LR_GRID),
        "offline_selection_rule": (
            "argmin frozen val_bpc over offline_lr_grid, seed=0, budget=M*T_test; tie -> smaller lr"
        ),
        "ng_alpha_grid": list(NG_ALPHA_GRID),
        "ng_eta_grid": list(NG_ETA_GRID),
        "gate_refs": {"G1": GATE1, "G2": GATE2, "tolerance": GATE_TOL},
        "flops_rule": (
            "online stream run 6*N*M*T_stream (T_test=12160, T_val=13696); val tuning adds "
            "100% of all candidate val runs; fixed no tuning; offline 6N*processed+2N*T_test; "
            "ngram 75 update/40 frozen eval"
        ),
    }
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "device": "cpu",
    }
    source_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    signature = {
        "data_sha256": sha256,
        "env": env,
        "config": config,
        "split": {"new": stats_new, "legacy": stats_old},
        "source_sha256": source_sha,
    }

    memo: dict[str, dict] = {}
    resumed = False
    if CHECKPOINT.exists():
        try:
            cp = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            cp = None
            print(f"[checkpoint] unreadable, ignoring: {exc}", flush=True)
        if cp is not None and cp.get("signature") == signature:
            memo = cp.get("runs", {})
            resumed = True
            print(f"[checkpoint] resumed {len(memo)} cached runs", flush=True)
        else:
            print("[checkpoint] signature mismatch or fresh run", flush=True)

    def save_checkpoint() -> None:
        CHECKPOINT.write_text(
            json.dumps({"signature": signature, "runs": memo}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    def cached(key: str, fn):
        if key in memo:
            print(f"[skip] {key}", flush=True)
            return memo[key]
        rec = fn()
        memo[key] = rec
        save_checkpoint()
        return rec

    def run_online(scale, seed, x, y, schedule, lr, M, stream):
        model = make_model(V, scale, seed)
        t0 = time.perf_counter()
        ev = run_online_stream(model, x, y, schedule, lr, M)
        wall = time.perf_counter() - t0
        params = params_map[scale]
        return {
            "scale": scale,
            "seed": seed,
            "schedule": schedule,
            "lr": lr,
            "M": M,
            "stream": stream,
            "bpc": round(ev["bpc"], 5),
            "bpc_raw": ev["bpc"],
            "chars": ev["chars"],
            "gradient_steps": ev["gradient_steps"],
            "lr_start": round(ev["lr_start"], 12),
            "lr_end": round(ev["lr_end"], 12),
            "lr_peak": round(ev["lr_peak"], 12),
            "total_lr_dose": round(ev["total_lr_dose"], 9),
            "mean_lr": round(ev["mean_lr"], 12),
            "total_flops": int(6 * params * M * ev["chars"]),
            "wall_sec": round(wall, 2),
        }

    # ---------- 1. legacy gates (must pass before interpreting tuning arms) ----------
    gates = {}
    for gate in (GATE1, GATE2):
        runs = []
        for seed in SEEDS:
            rec = cached(
                f"gate|{gate['name']}|seed={seed}",
                lambda g=gate, s=seed: run_online(
                    g["scale"], s, xte_old, yte_old, "const", g["lr"], g["M"], "legacy_test"
                ),
            )
            runs.append(rec)
            if f"gate|{gate['name']}|seed={seed}" == list(memo.keys())[-1]:
                print(
                    f"[{gate['name']}] {gate['scale']} M={gate['M']} lr={gate['lr']:.1e} "
                    f"seed={seed} bpc={rec['bpc']:.5f} sec={rec['wall_sec']}",
                    flush=True,
                )
        mean_bpc = sum(r["bpc"] for r in runs) / len(runs)
        diff = mean_bpc - gate["ref"]
        passed = abs(diff) <= GATE_TOL
        gates[gate["name"]] = {
            **gate,
            "tolerance": GATE_TOL,
            "runs": runs,
            "mean_test_bpc": round(mean_bpc, 5),
            "diff": round(diff, 6),
            "pass": bool(passed),
        }
        print(
            f"[gate {gate['name']}] mean={mean_bpc:.5f} ref={gate['ref']} diff={diff:+.6f} "
            f"{'PASS' if passed else 'FAIL'}",
            flush=True,
        )

    def write_raw(extra=None) -> None:
        raw = {
            "experiment": "20261219-dose-confirm",
            "date": "2026-12-19",
            "env": env,
            "data": {
                "path": "model-lab/examples/foundation/pretraining.txt",
                "sha256": sha256,
                "bytes": len(raw_bytes),
                "chars": len(text),
                "vocab": V,
                "paragraphs": n_paras,
                "uniform_bpc": math.log2(V),
            },
            "config": config,
            "split": {"new": stats_new, "legacy": stats_old},
            "gates": gates,
        }
        if extra:
            raw.update(extra)
        raw["wall_sec_total"] = round(time.perf_counter() - t_start, 1)
        OUT.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[done] wrote {OUT} wall={raw['wall_sec_total']}s", flush=True)

    if not (gates["G1"]["pass"] and gates["G2"]["pass"]):
        write_raw({"stopped": "gate failure; tuning arms not run"})
        return

    # ---------- 2. n-gram baseline on new split ----------
    ngram = cached(
        "ngram|new_split",
        lambda: ngram_validate_and_test(parts_new["train"], parts_new["val"], parts_new["test"], V),
    )
    print(
        f"[ngram] selected={ngram['selected']} online={ngram['online']['test_bpc']:.4f}@{ngram['online']['total_flops']} "
        f"frozen={ngram['frozen']['test_bpc']:.4f}@{ngram['frozen']['total_flops']}",
        flush=True,
    )

    # ---------- 3. Offline anchors on new split ----------
    offline: dict = {}
    for scale in SCALES:
        offline[scale] = {}
        for M in MULTS:
            budget = M * T_TEST
            sweep = []
            selected = None
            for lr in OFFLINE_LR_GRID:
                def _offline_val(sc=scale, m=M, lr_=lr):
                    model = make_model(V, sc, 0)
                    t0 = time.perf_counter()
                    tr = train_offline(model, xtr_n, ytr_n, m * T_TEST, lr_, seed=0)
                    ev = eval_frozen(model, xva_n, yva_n)
                    wall = time.perf_counter() - t0
                    p = params_map[sc]
                    return {
                        "scale": sc,
                        "M": m,
                        "lr": lr_,
                        "seed": 0,
                        "val_bpc": round(ev["bpc"], 5),
                        "val_bpc_raw": ev["bpc"],
                        "processed_chars": tr["processed_chars"],
                        "steps": tr["steps"],
                        "epochs": tr["epochs"],
                        "total_flops": int(6 * p * tr["processed_chars"] + 2 * p * ev["chars"]),
                        "wall_sec": round(wall, 2),
                    }

                rec = cached(f"offline_val|{scale}|M={M}|lr={lr}", _offline_val)
                sweep.append(rec)
                if selected is None or rec["val_bpc_raw"] < selected["val_bpc_raw"]:
                    selected = rec
            sel_lr = float(selected["lr"])
            print(f"[offline select] {scale} M={M} lr={sel_lr:g} val={selected['val_bpc']:.5f}", flush=True)
            runs = []
            for seed in SEEDS:
                def _offline_test(sc=scale, m=M, lr_=sel_lr, sd=seed):
                    model = make_model(V, sc, sd)
                    t0 = time.perf_counter()
                    tr = train_offline(model, xtr_n, ytr_n, m * T_TEST, lr_, seed=sd)
                    ev = eval_frozen(model, xte_n, yte_n)
                    wall = time.perf_counter() - t0
                    p = params_map[sc]
                    return {
                        "scale": sc,
                        "M": m,
                        "lr": lr_,
                        "seed": sd,
                        "test_bpc": round(ev["bpc"], 5),
                        "test_bpc_raw": ev["bpc"],
                        "processed_chars": tr["processed_chars"],
                        "steps": tr["steps"],
                        "epochs": tr["epochs"],
                        "total_flops": int(6 * p * tr["processed_chars"] + 2 * p * ev["chars"]),
                        "wall_sec": round(wall, 2),
                    }

                rec = cached(f"offline_test|{scale}|M={M}|seed={seed}", _offline_test)
                runs.append(rec)
                if f"offline_test|{scale}|M={M}|seed={seed}" == list(memo.keys())[-1]:
                    print(
                        f"[offline test] {scale} M={M} seed={seed} bpc={rec['test_bpc']:.5f} "
                        f"chars={rec['processed_chars']} sec={rec['wall_sec']}",
                        flush=True,
                    )
            mean_bpc = sum(r["test_bpc"] for r in runs) / len(runs)
            mean_flops = sum(r["total_flops"] for r in runs) / len(runs)
            offline[scale][str(M)] = {
                "val_selection": {
                    "lr": sel_lr,
                    "val_bpc": selected["val_bpc"],
                    "sweep": sweep,
                },
                "budget_target": budget,
                "runs": runs,
                "mean_test_bpc": round(mean_bpc, 5),
                "mean_total_flops": int(mean_flops),
            }
            print(
                f"[offline] {scale} M={M} lr={sel_lr:g} mean_bpc={mean_bpc:.4f} "
                f"flops={mean_flops/1e9:.2f}G",
                flush=True,
            )

    # ---------- 4. online val tuning (const & cos) ----------
    tuning: dict = {}
    for scale in SCALES:
        tuning[scale] = {}
        for schedule in SCHEDULES:
            tuning[scale][schedule] = {}
            for M in MULTS:
                sweep = []
                selected = None
                for lr in LR_GRID:
                    key = f"val|{scale}|{schedule}|M={M}|lr={lr}|seed=0"
                    def _val(sc=scale, sch=schedule, m=M, lr_=lr):
                        rec = run_online(sc, 0, xva_n, yva_n, sch, lr_, m, "val_new")
                        rec["val_bpc"] = rec.pop("bpc")
                        rec["val_bpc_raw"] = rec.pop("bpc_raw")
                        return rec

                    rec = cached(key, _val)
                    sweep.append(rec)
                    if selected is None or rec["val_bpc_raw"] < selected["val_bpc_raw"]:
                        selected = rec
                    if key == list(memo.keys())[-1]:
                        print(
                            f"[val] {scale} {schedule} M={M} lr={lr:g} bpc={rec['val_bpc']:.5f} "
                            f"sec={rec['wall_sec']}",
                            flush=True,
                        )
                tune_flops_total = sum(r["total_flops"] for r in sweep)
                tuning[scale][schedule][str(M)] = {
                    "selected_lr": float(selected["lr"]),
                    "selected_val_bpc": selected["val_bpc"],
                    "sweep": [
                        {
                            "lr": r["lr"],
                            "val_bpc": r["val_bpc"],
                            "val_bpc_raw": r["val_bpc_raw"],
                            "total_flops": r["total_flops"],
                            "total_lr_dose": r["total_lr_dose"],
                            "wall_sec": r["wall_sec"],
                        }
                        for r in sweep
                    ],
                    "tune_flops_total": int(tune_flops_total),
                    "tune_runs": len(sweep),
                }
                print(
                    f"[select] {scale} {schedule} M={M} lr*={selected['lr']:g} "
                    f"val_bpc={selected['val_bpc']:.5f} tune_flops={tune_flops_total/1e9:.2f}G",
                    flush=True,
                )

    # ---------- 5. fixed baseline on new test split ----------
    fixed: dict = {}
    for scale in SCALES:
        fixed[scale] = {}
        for M in MULTS:
            runs = []
            for seed in SEEDS:
                key = f"fixed|{scale}|M={M}|seed={seed}"
                rec = cached(
                    key,
                    lambda sc=scale, m=M, sd=seed: run_online(
                        sc, sd, xte_n, yte_n, "const", FIXED_LR, m, "test_new"
                    ),
                )
                runs.append(rec)
                if key == list(memo.keys())[-1]:
                    print(
                        f"[fixed] {scale} M={M} seed={seed} bpc={rec['bpc']:.5f} sec={rec['wall_sec']}",
                        flush=True,
                    )
            mean_bpc = sum(r["bpc"] for r in runs) / len(runs)
            mean_flops = sum(r["total_flops"] for r in runs) / len(runs)
            fixed[scale][str(M)] = {
                "lr": FIXED_LR,
                "schedule": "const",
                "runs": runs,
                "mean_test_bpc": round(mean_bpc, 5),
                "mean_total_flops": int(mean_flops),
            }
            print(
                f"[fixed] {scale} M={M} mean_bpc={mean_bpc:.4f} flops={mean_flops/1e9:.2f}G",
                flush=True,
            )

    # ---------- 6. tuned arms on new test split ----------
    tuned_test: dict = {}
    for scale in SCALES:
        tuned_test[scale] = {}
        for schedule in SCHEDULES:
            tuned_test[scale][schedule] = {}
            for M in MULTS:
                sel_lr = tuning[scale][schedule][str(M)]["selected_lr"]
                runs = []
                for seed in SEEDS:
                    key = f"tuned|{scale}|{schedule}|M={M}|seed={seed}"
                    rec = cached(
                        key,
                        lambda sc=scale, sch=schedule, m=M, sd=seed, lr_=sel_lr: run_online(
                            sc, sd, xte_n, yte_n, sch, lr_, m, "test_new"
                        ),
                    )
                    rec["selected_lr"] = sel_lr
                    runs.append(rec)
                    if key == list(memo.keys())[-1]:
                        print(
                            f"[tuned] {scale} {schedule} M={M} seed={seed} lr*={sel_lr:g} "
                            f"bpc={rec['bpc']:.5f} sec={rec['wall_sec']}",
                            flush=True,
                        )
                mean_bpc = sum(r["bpc"] for r in runs) / len(runs)
                mean_flops = sum(r["total_flops"] for r in runs) / len(runs)
                tuned_test[scale][schedule][str(M)] = {
                    "lr": sel_lr,
                    "runs": runs,
                    "mean_test_bpc": round(mean_bpc, 5),
                    "mean_total_flops": int(mean_flops),
                }
                print(
                    f"[tuned] {scale} {schedule} M={M} lr*={sel_lr:g} mean_bpc={mean_bpc:.4f} "
                    f"flops={mean_flops/1e9:.2f}G",
                    flush=True,
                )

    write_raw(
        {
            "ngram": ngram,
            "offline": offline,
            "online": {"fixed": fixed, "tuning": tuning, "tuned_test": tuned_test},
        }
    )


if __name__ == "__main__":
    main()

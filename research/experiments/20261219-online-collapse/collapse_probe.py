# -*- coding: utf-8 -*-
"""P0b high-budget pure-online collapse diagnostic (pre-registered in PROTOCOL.md).

Arms (all use matched total model FLOPs, fixed lr0=3e-3 from P0 val selection):
  - baseline: replicate P0 online_stream_gru (M inner steps on the current chunk)
  - clip: baseline + clip_grad_norm_(1.0) before each AdamW step
  - decay: baseline + cosine lr decay from lr0 to 0.1*lr0 over the stream
  - replay: step 0 on current chunk (scored before update); steps 1..M-1 sample
            a chunk uniformly (with replacement) from a FIFO buffer of the last
            64 seen chunks (current included).

Run from repo root using model-lab venv:
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261219-online-collapse/collapse_probe.py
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
SPLIT_SEED = 20261218
SEEDS = (0, 1, 2)
SCALES = {"medium": (24, 64), "large": (32, 128)}
MULTS = (4, 8, 16)
ARMS = ("baseline", "clip", "decay", "replay")
LR0 = 3e-3
CLIP_NORM = 1.0
REPLAY_CAP = 64
REPLAY_RNG_BASE = 10000
LN2 = math.log(2.0)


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


def run_stream(
    model: CharGRU,
    x: torch.Tensor,
    y: torch.Tensor,
    arm: str,
    inner_steps: int,
    lr0: float,
    seed: int,
) -> dict:
    """Prequential stream: block-i loss is scored before its step-0 update."""
    opt = AdamW(model.parameters(), lr=lr0)
    n_chunks = int(x.shape[0])
    total_steps = n_chunks * inner_steps
    total_bits = 0.0
    total = 0
    model.train()

    replay_rng = random.Random(REPLAY_RNG_BASE + seed)
    replay_buffer: list[tuple[torch.Tensor, torch.Tensor]] = []

    clipped_steps = 0
    grad_norm_sum = 0.0
    grad_norm_max = 0.0
    grad_norm_steps = 0

    global_step = 0
    for i in range(n_chunks):
        cur_x = x[i : i + 1]
        cur_y = y[i : i + 1]
        if arm == "replay":
            replay_buffer.append((cur_x, cur_y))
            if len(replay_buffer) > REPLAY_CAP:
                replay_buffer.pop(0)

        for step in range(inner_steps):
            if arm == "replay" and step > 0:
                xb, yb = replay_buffer[replay_rng.randrange(len(replay_buffer))]
            else:
                xb, yb = cur_x, cur_y

            if arm == "decay":
                frac = global_step / (total_steps - 1) if total_steps > 1 else 0.0
                lr = lr0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for group in opt.param_groups:
                    group["lr"] = lr

            logits = model(xb)
            loss = cross_entropy_loss(logits, yb)
            if step == 0:
                total_bits += loss.item() * yb.numel() / LN2
                total += int(yb.numel())

            opt.zero_grad()
            loss.backward()
            if arm == "clip":
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                norm_val = float(total_norm)
                grad_norm_sum += norm_val
                grad_norm_max = max(grad_norm_max, norm_val)
                grad_norm_steps += 1
                if norm_val > CLIP_NORM:
                    clipped_steps += 1
            opt.step()
            global_step += 1

    out = {
        "bpc": total_bits / total,
        "chars": total,
        "inner_steps": inner_steps,
        "gradient_steps": global_step,
    }
    if arm == "clip":
        out["clip_norm"] = CLIP_NORM
        out["grad_norm_mean"] = round(grad_norm_sum / grad_norm_steps, 6)
        out["grad_norm_max"] = round(grad_norm_max, 6)
        out["clipped_step_frac"] = round(clipped_steps / grad_norm_steps, 6)
    if arm == "decay":
        out["lr_start"] = lr0
        out["lr_end"] = lr0 * 0.1
    if arm == "replay":
        out["replay_capacity"] = REPLAY_CAP
        out["replay_rng_seed"] = REPLAY_RNG_BASE + seed
    return out


def main() -> None:
    torch.set_num_threads(16)
    t_start = time.perf_counter()
    raw_bytes = DATA.read_bytes()
    text = raw_bytes.decode("utf-8")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    tok_full = CharacterTokenizer.from_text(text)
    V = tok_full.vocab_size

    print(f"[data] chars={len(text)} vocab={V} sha256={sha256[:16]}...", flush=True)

    parts, n_paras = split_paragraphs(text)
    enc = {k: tok_full.encode(v) for k, v in parts.items()}
    xtr, ytr = build_chunks(enc["train"])
    xva, yva = build_chunks(enc["val"])
    xte, yte = build_chunks(enc["test"])
    T = int(yte.numel())
    n_chunks = int(xte.shape[0])
    train_chars_epoch = int(ytr.numel())
    print(
        f"[split] paras={n_paras} train_chunks={xtr.shape[0]} val_chunks={xva.shape[0]} "
        f"test_chunks={n_chunks} T={T}",
        flush=True,
    )

    result: dict = {
        "experiment": "20261219-online-collapse",
        "date": "2026-12-19",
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
            "threads": torch.get_num_threads(),
            "seeds": list(SEEDS),
            "scales": {k: {"emb": v[0], "hid": v[1]} for k, v in SCALES.items()},
            "mults": list(MULTS),
            "arms": list(ARMS),
            "lr0": LR0,
            "clip_norm": CLIP_NORM,
            "replay_capacity": REPLAY_CAP,
            "replay_rng_base": REPLAY_RNG_BASE,
            "flops_rule": (
                "6N per char step (one forward+backward of a 64-char chunk per inner step); "
                "clip adds 4N per inner step for global-norm compute/scale; decay/replay add 0 model FLOPs"
            ),
            "tuning": "none this run; lr0=3e-3 reused from P0 val selection for medium/large M=4/8/16",
        },
        "split": {
            "chars": {k: len(v) for k, v in parts.items()},
            "train_chunks": int(xtr.shape[0]),
            "val_chunks": int(xva.shape[0]),
            "test_chunks": n_chunks,
            "train_chars_epoch": train_chars_epoch,
            "val_chars": int(yva.numel()),
            "test_chars": T,
            "uniform_bpc": math.log2(V),
        },
        "results": {},
    }

    for scale in ("medium", "large"):
        params = count_params(make_model(V, scale, 0))
        result["results"][scale] = {"params": params, "arms": {arm: {} for arm in ARMS}}

    source_sha = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    signature = {
        "data_sha256": sha256,
        "env": result["env"],
        "config": result["config"],
        "source_sha256": source_sha,
    }
    completed: set[str] = set()
    resumed = False
    if CHECKPOINT.exists():
        try:
            cp = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            cp = None
            print(f"[checkpoint] unreadable, ignoring: {exc}", flush=True)
        if cp is not None:
            if cp.get("signature") == signature:
                result["results"] = cp["results"]
                completed = set(cp.get("completed", []))
                resumed = True
                print(f"[checkpoint] resumed {len(completed)} completed cells", flush=True)
            else:
                print("[checkpoint] signature mismatch, ignoring checkpoint", flush=True)

    def save_checkpoint() -> None:
        CHECKPOINT.write_text(
            json.dumps(
                {"signature": signature, "completed": sorted(completed), "results": result["results"]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    for scale in ("medium", "large"):
        params = count_params(make_model(V, scale, 0))
        for arm in ARMS:
            for M in MULTS:
                key = f"{scale}|{arm}|{M}"
                if key in completed:
                    print(f"[{scale}] {arm:8s} M={M:2d} skipped (checkpoint)", flush=True)
                    continue
                runs = []
                for seed in SEEDS:
                    m = make_model(V, scale, seed)
                    t0 = time.perf_counter()
                    ev = run_stream(m, xte, yte, arm, inner_steps=M, lr0=LR0, seed=seed)
                    wall = time.perf_counter() - t0
                    steps = n_chunks * M
                    if arm == "clip":
                        flops = 6 * params * T * M + 4 * params * steps
                    else:
                        flops = 6 * params * T * M
                    run = {
                        "seed": seed,
                        "lr": LR0,
                        "inner_steps": M,
                        "test_bpc": round(ev["bpc"], 5),
                        "total_flops": int(flops),
                        "wall_sec": round(wall, 2),
                    }
                    for k in (
                        "clip_norm",
                        "grad_norm_mean",
                        "grad_norm_max",
                        "clipped_step_frac",
                        "lr_start",
                        "lr_end",
                        "replay_capacity",
                        "replay_rng_seed",
                    ):
                        if k in ev:
                            run[k] = ev[k]
                    runs.append(run)
                mean_bpc = sum(r["test_bpc"] for r in runs) / len(runs)
                mean_flops = sum(r["total_flops"] for r in runs) / len(runs)
                result["results"][scale]["arms"][arm][str(M)] = {
                    "runs": runs,
                    "mean_test_bpc": round(mean_bpc, 5),
                    "mean_total_flops": int(mean_flops),
                }
                print(
                    f"[{scale}] {arm:8s} M={M:2d} lr={LR0:.0e} "
                    f"bpc={mean_bpc:.4f} flops={mean_flops/1e9:.2f}G "
                    f"sec={sum(r['wall_sec'] for r in runs):.1f}",
                    flush=True,
                )
                completed.add(key)
                save_checkpoint()

    result["wall_sec_total"] = round(time.perf_counter() - t_start, 1)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[done] wrote {OUT} wall={result['wall_sec_total']}s", flush=True)


if __name__ == "__main__":
    main()

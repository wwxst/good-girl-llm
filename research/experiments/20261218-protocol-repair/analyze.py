# -*- coding: utf-8 -*-
"""Read-only analysis for the P0 protocol-repair experiment.

Usage (repo root):
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261218-protocol-repair/analyze.py

Prints markdown tables and pre-registered criterion checks from raw.json.
Does not write raw.json or change any hyperparameter.
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
RAW = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "raw.json"

SEEDS = (0, 1, 2)
SCALES = ("small", "medium", "large")
MULTS = (1, 2, 4, 8, 16)


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def f3(x):
    return f"{x:.3f}"


def f1(x):
    return f"{x:.1f}"


def fmt_flops(x):
    return f"{x / 1e9:.2f}G"


def seed_runs(block):
    runs = block["runs"]
    seeds = [r["seed"] for r in runs]
    if tuple(seeds) != SEEDS:
        raise SystemExit(f"unexpected seeds: {seeds}")
    return runs


def bpc_mean(block):
    return mean([r["test_bpc"] for r in seed_runs(block)])


def flops_mean(block):
    return mean([r["total_flops"] for r in seed_runs(block)])


def diff_counts(block_a, block_b):
    """Count seeds where a has lower test bpc than b (a better)."""
    ra = {r["seed"]: r["test_bpc"] for r in block_a["runs"]}
    rb = {r["seed"]: r["test_bpc"] for r in block_b["runs"]}
    better = sum(1 for s in SEEDS if ra[s] < rb[s])
    diffs = [round(rb[s] - ra[s], 5) for s in SEEDS]  # positive = a better
    return better, diffs


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"missing {RAW}")
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    sd = raw["same_distribution"]
    V = raw["data"]["vocab"]
    uniform = math.log2(V)
    ng = sd["ngram"]
    ng_on = ng["online"]
    ng_fr = ng["frozen"]
    T = sd["test_chars"]
    train_chars = sd["train_chars_epoch"]

    print("# P0 analysis (read-only)")
    print()
    print(
        f"- data chars={raw['data']['chars']} vocab={V} sha256={raw['data']['sha256'][:16]}… "
        f"split_seed={raw['data']['split_seed']}"
    )
    print(
        f"- same-dist split chars: train={sd['split_chars']['train']} val={sd['split_chars']['val']} "
        f"test={sd['split_chars']['test']}; chunked: train={train_chars} val={sd['val_chars']} test={T}"
    )
    print(
        f"- uniform bpc={uniform:.4f}; ngram selected alpha={ng['selected']['alpha']} "
        f"eta={ng['selected']['eta']} (val bpc={ng['selected']['val_bpc']:.4f})"
    )
    print(
        f"- n-gram same-dist: online test={ng_on['test_bpc']:.4f} bpc, FLOPs={ng_on['total_flops']:,}; "
        f"frozen test={ng_fr['test_bpc']:.4f} bpc, FLOPs={ng_fr['total_flops']:,}"
    )
    print()

    # ---------------- accounting checks ----------------
    print("## Accounting checks")
    issues = []
    for scale in SCALES:
        s = sd["scales"][scale]
        P = s["params"]
        for M in MULTS:
            off = s["offline"][str(M)]
            for r in seed_runs(off):
                exp = 6 * P * r["train"]["processed_chars"] + 2 * P * T
                if abs(exp - r["total_flops"]) > 1:
                    issues.append(f"offline {scale} M={M} seed={r['seed']} flops mismatch")
                if r["train"]["processed_chars"] < M * T:
                    issues.append(f"offline {scale} M={M} seed={r['seed']} under-trained")
            if M >= 2:
                oo = s["offline_plus_online"][str(M)]
                for r in seed_runs(oo):
                    exp = 6 * P * (r["train"]["processed_chars"] + r["online_chars_processed"])
                    if abs(exp - r["total_flops"]) > 1:
                        issues.append(f"off+on {scale} M={M} seed={r['seed']} flops mismatch")
                    if r["online_chars_processed"] != T:
                        issues.append(f"off+on {scale} M={M} seed={r['seed']} online chars != T")
            po = s["pure_online"][str(M)]
            for r in seed_runs(po):
                exp = 6 * P * T * M
                if abs(exp - r["total_flops"]) > 1:
                    issues.append(f"online {scale} M={M} seed={r['seed']} flops mismatch")
                if r["inner_steps"] != M:
                    issues.append(f"online {scale} M={M} seed={r['seed']} inner_steps != M")
    print("- formula/seed checks: " + ("OK" if not issues else "; ".join(issues[:10])))
    print(
        "- note: Offline total FLOPs includes frozen test forward (2N·T); Offline+Online total does not add a separate "
        "frozen forward; Ratio columns show actual totals."
    )
    print()

    # ---------------- sanity check ----------------
    print("## Pre-registered sanity check (Offline at M=16)")
    print()
    print(
        "| scale | offline test mean | seed0 test | val (seed0, selected lr) | mean-val | seed0-val | < uniform? | <=1.0? |"
    )
    print("|---|---:|---:|---:|---:|---:|---|---|")
    sanity_pass = True
    for scale in SCALES:
        s = sd["scales"][scale]
        off16 = s["offline"]["16"]
        tm = bpc_mean(off16)
        seed0_test = off16["runs"][0]["test_bpc"]
        vb = off16["val_selection"]["val_bpc"]
        diff = tm - vb
        diff0 = seed0_test - vb
        c1 = tm < uniform
        c2 = diff <= 1.0
        sanity_pass = sanity_pass and c1 and c2
        print(
            f"| {scale} | {tm:.4f} | {seed0_test:.4f} | {vb:.4f} | {diff:+.4f} | {diff0:+.4f} | "
            f"{'yes' if c1 else 'NO'} | {'yes' if c2 else 'NO'} |"
        )
    print()
    print("Sanity global pass (criterion uses mean test vs seed0 val): " + ("PASS" if sanity_pass else "FAIL"))
    print("Note: val is selected on seed 0 only; seed0-val is the like-for-like comparison, mean-val is the pre-registered check as written.")
    print()

    # ---------------- main tables ----------------
    print("## Same-distribution results (mean over 3 seeds unless stated)")
    print()
    for scale in SCALES:
        s = sd["scales"][scale]
        P = s["params"]
        print(f"### scale={scale} params={P:,}")
        print()
        print(
            "| M | target chars | Offline bpc (val) | Off+Online bpc | PureOnline bpc | "
            "d on-off | off>on seeds | d (off+on)-off | off+on>off seeds | Offline FLOPs | Off+On FLOPs | Online FLOPs | actual train chars (off/off+on) |"
        )
        print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for M in MULTS:
            off = s["offline"][str(M)]
            off_b = bpc_mean(off)
            off_v = off["val_selection"]["val_bpc"]
            actual_chars = [r["train"]["processed_chars"] for r in off["runs"]]
            if M >= 2:
                oo = s["offline_plus_online"][str(M)]
                oo_b = bpc_mean(oo)
                d_on = off_b - oo_b  # positive = offline+online better than offline
                on_seeds, _ = diff_counts(oo, off)
                actual_oo = [r["train"]["processed_chars"] for r in oo["runs"]]
                actual = f"{min(actual_chars)}-{max(actual_chars)} / {min(actual_oo)}-{max(actual_oo)}"
                oo_str = f"{oo_b:.4f}"
                d_on_str = f"{d_on:+.4f}"
                on_seeds_str = f"{on_seeds}/3"
                oo_flops_str = fmt_flops(flops_mean(oo))
            else:
                actual = f"{min(actual_chars)}-{max(actual_chars)} / n/a"
                oo_str = "n/a"
                d_on_str = "n/a"
                on_seeds_str = "n/a"
                oo_flops_str = "n/a"
            po = s["pure_online"][str(M)]
            po_b = bpc_mean(po)
            d_po = off_b - po_b  # positive = pure online better than offline
            po_seeds, _ = diff_counts(po, off)
            row = [
                str(M),
                str(M * T),
                f"{off_b:.4f} ({off_v:.4f})",
                oo_str,
                f"{po_b:.4f}",
                f"{d_po:+.4f}",
                f"{po_seeds}/3",
                d_on_str,
                on_seeds_str,
                fmt_flops(flops_mean(off)),
                oo_flops_str,
                fmt_flops(flops_mean(po)),
                actual,
            ]
            print("| " + " | ".join(row) + " |")
        print()

    # ---------------- criterion checks ----------------
    print("## Pre-registered criterion checks")
    print()
    print("### Pure online vs matched-budget Offline (criterion: improvement >= 0.2 bpc, >=2/3 seeds same direction, >=2 budgets)")
    print()
    print("| scale | M | offline bpc | online bpc | improvement (off-on) | seeds online<off | pass cell |")
    print("|---|---:|---:|---:|---:|---:|---|")
    cells = 0
    for scale in SCALES:
        s = sd["scales"][scale]
        scale_pass = 0
        for M in MULTS:
            off = s["offline"][str(M)]
            po = s["pure_online"][str(M)]
            d = bpc_mean(off) - bpc_mean(po)
            cnt, _ = diff_counts(po, off)
            ok = (d >= 0.2) and (cnt >= 2)
            cells += int(ok)
            scale_pass += int(ok)
            print(f"| {scale} | {M} | {bpc_mean(off):.4f} | {bpc_mean(po):.4f} | {d:+.4f} | {cnt}/3 | {'PASS' if ok else 'no'} |")
        print(f"| **{scale} subtotal** | | | | | | {scale_pass}/5 cells |")
    print()
    print(f"Total passing cells: {cells}/15 (criterion wording does not specify scale; report per-scale and total counts above).")
    print()

    print("### Offline+Online vs matched-budget Offline (criterion: improvement >= 0.1 bpc, 3/3 seeds same direction, >=2 budgets)")
    print()
    print("| scale | M | offline bpc | off+on bpc | improvement (off - off+on) | seeds off+on<off | pass cell |")
    print("|---|---:|---:|---:|---:|---:|---|")
    cells2 = 0
    for scale in SCALES:
        s = sd["scales"][scale]
        scale_pass = 0
        for M in (2, 4, 8, 16):
            off = s["offline"][str(M)]
            oo = s["offline_plus_online"][str(M)]
            d = bpc_mean(off) - bpc_mean(oo)
            cnt, _ = diff_counts(oo, off)
            ok = (d >= 0.1) and (cnt == 3)
            cells2 += int(ok)
            scale_pass += int(ok)
            print(f"| {scale} | {M} | {bpc_mean(off):.4f} | {bpc_mean(oo):.4f} | {d:+.4f} | {cnt}/3 | {'PASS' if ok else 'no'} |")
        print(f"| **{scale} subtotal** | | | | | | {scale_pass}/4 cells |")
    print()
    print(f"Total passing cells: {cells2}/12.")
    print()

    # ---------------- n-gram comparison ----------------
    print("### Relative to n-gram strong baseline")
    print()
    print(
        f"- n-gram online: {ng_on['test_bpc']:.4f} bpc at total FLOPs {ng_on['total_flops']:,} "
        f"({ng_on['total_flops'] / (train_chars + T):.1f} FLOPs/char over train+test)"
    )
    print(
        f"- n-gram frozen: {ng_fr['test_bpc']:.4f} bpc at total FLOPs {ng_fr['total_flops']:,}"
    )
    print()
    print("| scale | M | Offline bpc / FLOPs (ratio vs n-gram online) | Off+On bpc / FLOPs (ratio) | Online bpc / FLOPs (ratio) | any neural <= ngram? |")
    print("|---|---:|---|---|---|---|")
    any_beat = False
    min_gap = None
    min_gap_label = None
    all_flops = []
    n_cond_cells = 0
    for scale in SCALES:
        s = sd["scales"][scale]
        for M in MULTS:
            off = s["offline"][str(M)]
            off_b = bpc_mean(off)
            off_f = flops_mean(off)
            all_flops.append((off_f, f"{scale} Offline M={M}"))
            n_cond_cells += 1
            parts = [f"{off_b:.4f} / {fmt_flops(off_f)} ({off_f / ng_on['total_flops']:.0f}x)"]
            cell_best = [(off_b, "Offline")]
            if M >= 2:
                oo = s["offline_plus_online"][str(M)]
                oo_b = bpc_mean(oo)
                oo_f = flops_mean(oo)
                all_flops.append((oo_f, f"{scale} Off+On M={M}"))
                n_cond_cells += 1
                cell_best.append((oo_b, "Off+On"))
                parts.append(f"{oo_b:.4f} / {fmt_flops(oo_f)} ({oo_f / ng_on['total_flops']:.0f}x)")
            else:
                parts.append("n/a")
            po = s["pure_online"][str(M)]
            po_b = bpc_mean(po)
            po_f = flops_mean(po)
            all_flops.append((po_f, f"{scale} PureOnline M={M}"))
            n_cond_cells += 1
            cell_best.append((po_b, "PureOnline"))
            parts.append(f"{po_b:.4f} / {fmt_flops(po_f)} ({po_f / ng_on['total_flops']:.0f}x)")
            best, best_name = min(cell_best, key=lambda t: t[0])
            beat = best <= ng_on["test_bpc"]
            any_beat = any_beat or beat
            gap = best - ng_on["test_bpc"]
            if min_gap is None or gap < min_gap:
                min_gap = gap
                min_gap_label = f"{scale} {best_name} M={M}"
            print(f"| {scale} | {M} | {parts[0]} | {parts[1]} | {parts[2]} | {'yes' if beat else 'no'} |")
    print()
    print(f"- neural condition cells checked: {n_cond_cells} (15 Offline + 12 Off+On + 15 PureOnline).")
    if any_beat:
        print(f"At least one neural cell beats/ties n-gram online bpc (best gap to n-gram = {min_gap:+.4f} bpc, {min_gap_label}).")
        print("Rough crossover multiplier: see first M/scale above that reaches n-gram; refine from table.")
    else:
        print(
            "No neural condition cell in tested budgets beats n-gram online bpc; closest neural cell is "
            f"{min_gap:+.4f} bpc above n-gram online (positive = worse than n-gram; {min_gap_label})."
        )
        max_all, max_label = max(all_flops)
        max_online = max(
            (flops_mean(sd["scales"][sc]["pure_online"][str(M)]) for sc in SCALES for M in MULTS)
        )
        print(
            f"Largest tested pure-online total FLOPs = {max_online:,} = {max_online / ng_on['total_flops']:.0f}x n-gram online."
        )
        print(
            f"Largest tested neural total FLOPs = {max_all:,} ({max_label}) = {max_all / ng_on['total_flops']:.0f}x n-gram online; "
            "crossover multiplier is > that (not reached)."
        )
    print()

    # ---------------- topic shift ----------------
    print("## Topic-shift stress split (secondary; medium scale reused hyperparameters)")
    print()
    ts = raw["topic_shift"]
    print(
        f"- chars: train={ts['split_chars']['train']} test={ts['split_chars']['test']}; "
        f"chunks: train={ts['train_chunks']} test={ts['test_chunks']}; test_chars T_s={ts['test_chars']}"
    )
    tn = ts["ngram"]
    print(
        f"- n-gram (same-dist selected): online test={tn['online']['test_bpc']:.4f}, "
        f"frozen test={tn['frozen']['test_bpc']:.4f}"
    )
    s = ts["scales"]["medium"]
    print()
    print("| M | Offline bpc (val sel lr) | Off+On bpc | Online bpc | d off-(off+on) | seeds off+on<off | d off-online | seeds online<off | Offline FLOPs | Off+On FLOPs | Online FLOPs |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for M in (2, 4, 8, 16):
        off = s["offline"][str(M)]
        oo = s["offline_plus_online"][str(M)]
        po = s["pure_online"][str(M)]
        ob, oob, pob = bpc_mean(off), bpc_mean(oo), bpc_mean(po)
        c_oo, _ = diff_counts(oo, off)
        c_po, _ = diff_counts(po, off)
        print(
            f"| {M} | {ob:.4f} | {oob:.4f} | {pob:.4f} | {ob - oob:+.4f} | {c_oo}/3 | "
            f"{ob - pob:+.4f} | {c_po}/3 | {fmt_flops(flops_mean(off))} | {fmt_flops(flops_mean(oo))} | {fmt_flops(flops_mean(po))} |"
        )
    print()
    print("### Topic-shift criterion check (Off+On improves >=0.2 bpc and 3/3 seeds, any M?)")
    passing = []
    for M in (2, 4, 8, 16):
        off = s["offline"][str(M)]
        oo = s["offline_plus_online"][str(M)]
        d = bpc_mean(off) - bpc_mean(oo)
        cnt, _ = diff_counts(oo, off)
        if d >= 0.2 and cnt == 3:
            passing.append((M, d, cnt))
    print(f"- Passing M values on topic shift: {passing if passing else 'none'}")
    print()

    # ---------------- per-seed appendix ----------------
    print("## Per-seed test bpc appendix (same-distribution)")
    print()
    for scale in SCALES:
        s = sd["scales"][scale]
        print(f"### {scale}")
        print()
        print("| M | Offline seeds 0/1/2 | Off+On seeds 0/1/2 | PureOnline seeds 0/1/2 |")
        print("|---:|---|---|---|")
        for M in MULTS:
            off = "/".join(f"{r['test_bpc']:.4f}" for r in s["offline"][str(M)]["runs"])
            if M >= 2:
                oo = "/".join(f"{r['test_bpc']:.4f}" for r in s["offline_plus_online"][str(M)]["runs"])
            else:
                oo = "n/a"
            po = "/".join(f"{r['test_bpc']:.4f}" for r in s["pure_online"][str(M)]["runs"])
            print(f"| {M} | {off} | {oo} | {po} |")
        print()

    print("## Run metadata")
    print()
    print(f"- wall_sec_total={raw.get('wall_sec_total')}")
    print(f"- env={raw.get('env')}")
    print(f"- offline LR grid={raw['config']['offline_lr_grid']}; adapt={raw['config']['adapt_lr_grid']}; online={raw['config']['online_lr_grid']}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Read-only analysis for P0b (20261219-online-collapse).

Usage (from repo root):
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261219-online-collapse/analyze.py
"""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw.json"
P0_RAW = HERE.parent / "20261218-protocol-repair" / "raw.json"

SEEDS = (0, 1, 2)
SCALES = ("medium", "large")
MULTS = (4, 8, 16)
ARMS = ("baseline", "clip", "decay", "replay")
RULES = ("clip", "decay", "replay")


def mean(xs):
    return sum(xs) / len(xs)


def pstd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def ms(xs):
    return f"{mean(xs):.4f}±{pstd(xs):.4f}"


def main() -> None:
    r = json.loads(RAW.read_text(encoding="utf-8"))
    p0 = json.loads(P0_RAW.read_text(encoding="utf-8"))
    sd = r["results"]
    p0_sd = p0["same_distribution"]["scales"]
    ng_on = p0["same_distribution"]["ngram"]["online"]
    ng_fr = p0["same_distribution"]["ngram"]["frozen"]

    print("# P0b analysis (read-only)")
    print()
    print(f"- experiment={r['experiment']} date={r['date']} env={r['env']}")
    print(
        f"- data: chars={r['data']['chars']} vocab={r['data']['vocab']} "
        f"sha256={r['data']['sha256'][:16]}... split_seed={r['data']['split_seed']}"
    )
    sp = r["split"]
    print(
        f"- split chars: train={sp['chars']['train']} val={sp['chars']['val']} "
        f"test={sp['chars']['test']}; chunks: train={sp['train_chunks']} "
        f"val={sp['val_chunks']} test={sp['test_chunks']}; T={sp['test_chars']}; "
        f"uniform_bpc={sp['uniform_bpc']:.4f}"
    )
    print(f"- lr0={r['config']['lr0']} (fixed; no tuning in P0b), clip={r['config']['clip_norm']}, replay_cap={r['config']['replay_capacity']}")
    print(f"- wall_sec_total={r['wall_sec_total']}")
    print(
        f"- P0 n-gram reference: online {ng_on['test_bpc']:.4f} bpc @ {ng_on['total_flops']:,} FLOPs; "
        f"frozen {ng_fr['test_bpc']:.4f} bpc @ {ng_fr['total_flops']:,} FLOPs"
    )
    print()

    # ---------------- accounting checks ----------------
    print("## Accounting checks")
    errs = []
    cells = 0
    for sc in SCALES:
        params = sd[sc]["params"]
        for arm in ARMS:
            for M in MULTS:
                cell = sd[sc]["arms"][arm][str(M)]
                cells += 1
                for run in cell["runs"]:
                    partial = 6 * params * sp["test_chars"] * M
                    extra = 4 * params * sp["test_chunks"] * M if arm == "clip" else 0
                    exp = int(partial + extra)
                    if run["total_flops"] != exp:
                        errs.append((sc, arm, M, run["seed"], run["total_flops"], exp))
                    if run["inner_steps"] != M:
                        errs.append((sc, arm, M, run["seed"], "inner_steps"))
                m = mean([x["test_bpc"] for x in cell["runs"]])
                if abs(m - cell["mean_test_bpc"]) > 1e-4:
                    errs.append((sc, arm, M, "mean_bpc", m, cell["mean_test_bpc"]))
                expected_n = len(SEEDS)
                if len(cell["runs"]) != expected_n:
                    errs.append((sc, arm, M, "n_runs", len(cell["runs"])))
    print(f"- cells checked: {cells}; formula/mean errors: {len(errs)}")
    for e in errs[:10]:
        print("  ERR", e)
    print(
        "- FLOPs: baseline/decay/replay = 6*N*T*M; clip adds 4*N*test_chunks*M "
        "(global-norm/scale approx, +1.04%)."
    )
    print()

    # ---------------- replication gate ----------------
    print("## Replication gate (baseline vs P0 mean, tolerance 0.005 bpc)")
    print()
    print("| scale | M | P0 mean | baseline mean | diff | pass |")
    print("|---|---:|---:|---:|---:|---|")
    gate_ok = True
    for sc in SCALES:
        for M in MULTS:
            cur = sd[sc]["arms"]["baseline"][str(M)]["mean_test_bpc"]
            ref = p0_sd[sc]["pure_online"][str(M)]["mean_test_bpc"]
            diff = cur - ref
            ok = abs(diff) <= 0.005
            gate_ok = gate_ok and ok
            print(f"| {sc} | {M} | {ref:.4f} | {cur:.4f} | {diff:+.5f} | {'PASS' if ok else 'FAIL'} |")
    print()
    print(f"Replication gate: {'PASS' if gate_ok else 'FAIL'}")
    print()

    # ---------------- main bpc table ----------------
    print("## Test bpc by scale, arm, budget (mean±population std over 3 seeds)")
    print()
    print("| scale | M | baseline | clip | decay | replay |")
    print("|---|---:|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            vals = [ms([x["test_bpc"] for x in sd[sc]["arms"][arm][str(M)]["runs"]]) for arm in ARMS]
            print(f"| {sc} | {M} | " + " | ".join(vals) + " |")
    print()

    # ---------------- FLOPs table ----------------
    print("## Mean total FLOPs (G = 1e9)")
    print()
    print("| scale | M | baseline | clip | decay | replay |")
    print("|---|---:|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            vals = [
                f"{sd[sc]['arms'][arm][str(M)]['mean_total_flops'] / 1e9:.2f}"
                for arm in ARMS
            ]
            print(f"| {sc} | {M} | " + " | ".join(vals) + " |")
    print()

    # ---------------- primary criteria ----------------
    print("## Pre-registered recovery criteria (M=16 primary; fixed lr0)")
    print(
        "- Delta16 = baseline(M=16) mean - rule(M=16) mean; positive = rule better. "
        "Recovery: Delta16 >= 0.2, 3/3 paired seeds improved, and rule M16 <= rule M4."
    )
    print()
    print(
        "| scale | rule | baseline M16 | rule M16 | Delta16 | seeds better | rule M4 | "
        "rule M16 <= rule M4 | status |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    rule_status = {}
    for sc in SCALES:
        base16 = sd[sc]["arms"]["baseline"]["16"]
        by_seed_base = {x["seed"]: x["test_bpc"] for x in base16["runs"]}
        for rule in RULES:
            cell16 = sd[sc]["arms"][rule]["16"]
            cell4 = sd[sc]["arms"][rule]["4"]
            by_seed_rule = {x["seed"]: x["test_bpc"] for x in cell16["runs"]}
            delta = base16["mean_test_bpc"] - cell16["mean_test_bpc"]
            n_better = sum(1 for s in SEEDS if by_seed_rule[s] < by_seed_base[s])
            no_reversal = cell16["mean_test_bpc"] <= cell4["mean_test_bpc"]
            if delta >= 0.2 and n_better == 3 and no_reversal:
                status = "RECOVERY"
            elif delta >= 0.2 and n_better == 3:
                status = "positive-not-recovered"
            else:
                status = "no-support"
            rule_status[(sc, rule)] = status
            print(
                f"| {sc} | {rule} | {base16['mean_test_bpc']:.4f} | {cell16['mean_test_bpc']:.4f} | "
                f"{delta:+.4f} | {n_better}/3 | {cell4['mean_test_bpc']:.4f} | "
                f"{'yes' if no_reversal else 'no'} | **{status}** |"
            )
    print()
    for rule in RULES:
        both = all(rule_status[(sc, rule)] == "RECOVERY" for sc in SCALES)
        any_rec = any(rule_status[(sc, rule)] == "RECOVERY" for sc in SCALES)
        print(
            f"- {rule}: two-scale recovery={'YES' if both else 'no'}; "
            f"any-scale recovery={'yes' if any_rec else 'no'}; "
            f"medium={rule_status[('medium', rule)]}, large={rule_status[('large', rule)]}"
        )
    print()

    # ---------------- secondary: M=8 improvements and monotonicity ----------------
    print("## Secondary: paired improvements vs baseline at M=8 and M=16")
    print()
    print("| scale | rule | Delta8 | seeds better M8 | Delta16 | seeds better M16 |")
    print("|---|---|---:|---:|---:|---:|")
    for sc in SCALES:
        base8 = sd[sc]["arms"]["baseline"]["8"]
        b8 = {x["seed"]: x["test_bpc"] for x in base8["runs"]}
        base16 = sd[sc]["arms"]["baseline"]["16"]
        b16 = {x["seed"]: x["test_bpc"] for x in base16["runs"]}
        for rule in RULES:
            c8 = sd[sc]["arms"][rule]["8"]
            c16 = sd[sc]["arms"][rule]["16"]
            r8 = {x["seed"]: x["test_bpc"] for x in c8["runs"]}
            r16 = {x["seed"]: x["test_bpc"] for x in c16["runs"]}
            d8 = base8["mean_test_bpc"] - c8["mean_test_bpc"]
            d16 = base16["mean_test_bpc"] - c16["mean_test_bpc"]
            n8 = sum(1 for s in SEEDS if r8[s] < b8[s])
            n16 = sum(1 for s in SEEDS if r16[s] < b16[s])
            print(f"| {sc} | {rule} | {d8:+.4f} | {n8}/3 | {d16:+.4f} | {n16}/3 |")
    print()

    # ---------------- diagnostic stats for clip ----------------
    print("## Clip diagnostic stats (pre-clip gradient norm)")
    print()
    print("| scale | M | mean of per-run mean norm | max norm | clipped step frac (mean) |")
    print("|---|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            runs = sd[sc]["arms"]["clip"][str(M)]["runs"]
            print(
                f"| {sc} | {M} | {mean([x['grad_norm_mean'] for x in runs]):.4f} | "
                f"{max(x['grad_norm_max'] for x in runs):.4f} | "
                f"{mean([x['clipped_step_frac'] for x in runs]):.4f} |"
            )
    print()

    # ---------------- reference comparison ----------------
    print("## Reference comparison (P0 Offline anchors and n-gram)")
    print()
    best_overall = None
    for sc in SCALES:
        for M in MULTS:
            vals = []
            for arm in ARMS:
                cell = sd[sc]["arms"][arm][str(M)]
                vals.append((cell["mean_test_bpc"], arm, cell["mean_total_flops"]))
            b, ba, bf = min(vals)
            if best_overall is None or b < best_overall[0]:
                best_overall = (b, sc, ba, M, bf)
            off = p0_sd[sc]["offline"][str(M)]
            print(
                f"- {sc} M={M}: best P0b mean = {b:.4f} ({ba}) @ {bf/1e9:.2f}G; "
                f"P0 Offline anchor = {off['mean_test_bpc']:.4f} @ {off['mean_total_flops']/1e9:.2f}G; "
                f"P0 Pure online = {p0_sd[sc]['pure_online'][str(M)]['mean_test_bpc']:.4f}; "
                f"gap to n-gram online {ng_on['test_bpc']:.4f} = {b - ng_on['test_bpc']:+.4f} bpc; "
                f"FLOPs ratio vs n-gram online = {bf / ng_on['total_flops']:.0f}x"
            )
    print()
    print(
        f"- Overall best P0b mean: {best_overall[0]:.4f} bpc ({best_overall[2]}, "
        f"{best_overall[1]} M={best_overall[3]}) @ {best_overall[4]/1e9:.2f}G; "
        f"n-gram online {ng_on['test_bpc']:.4f} @ {ng_on['total_flops']:,}; "
        f"any P0b condition <= n-gram online? "
        f"{'yes' if best_overall[0] <= ng_on['test_bpc'] else 'no'}."
    )
    print(
        f"- Largest tested P0b total FLOPs = "
        f"{max(sd[sc]['arms'][arm][str(M)]['mean_total_flops'] for sc in SCALES for arm in ARMS for M in MULTS):,}"
    )
    print()

    # ---------------- seed appendix ----------------
    print("## Per-seed appendix (seed 0/1/2 test bpc)")
    print()
    for sc in SCALES:
        print(f"**{sc}**")
        print()
        print("| M | arm | seed0 / seed1 / seed2 |")
        print("|---:|---|---|")
        for M in MULTS:
            for arm in ARMS:
                rs = sd[sc]["arms"][arm][str(M)]["runs"]
                vals = "/".join(f"{x['test_bpc']:.4f}" for x in sorted(rs, key=lambda x: x["seed"]))
                print(f"| {M} | {arm} | {vals} |")
        print()


if __name__ == "__main__":
    main()

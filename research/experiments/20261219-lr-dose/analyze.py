# -*- coding: utf-8 -*-
"""Read-only analysis for P0c (20261219-lr-dose).

Usage (from repo root):
  model-lab/.venv/Scripts/python.exe -X utf8 research/experiments/20261219-lr-dose/analyze.py
"""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw.json"
P0_RAW = HERE.parent / "20261218-protocol-repair" / "raw.json"
P0B_RAW = HERE.parent / "20261219-online-collapse" / "raw.json"

SEEDS = (0, 1, 2)
SCALES = ("medium", "large")
MULTS = (4, 8, 16)
ARMS = ("baseline", "dose_const", "dose_cos")
DOSE_ARMS = ("dose_const", "dose_cos")
LR0 = 3e-3
M_REF = 4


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
    p0b = json.loads(P0B_RAW.read_text(encoding="utf-8"))
    sd = r["results"]
    p0_sd = p0["same_distribution"]["scales"]
    p0b_sd = p0b["results"]
    ng_on = p0["same_distribution"]["ngram"]["online"]
    ng_fr = p0["same_distribution"]["ngram"]["frozen"]

    print("# P0c analysis (read-only)")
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
    cfg = r["config"]
    print(
        f"- lr0_ref={cfg['lr0_ref']} (fixed; no tuning), m_ref={cfg['m_ref']}, "
        f"D={cfg['dose_target_D']}"
    )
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
                if len(cell["runs"]) != len(SEEDS):
                    errs.append((sc, arm, M, "n_runs", len(cell["runs"])))
                ratios = []
                for run in cell["runs"]:
                    exp_flops = int(6 * params * sp["test_chars"] * M)
                    if run["total_flops"] != exp_flops:
                        errs.append((sc, arm, M, run["seed"], "flops", run["total_flops"], exp_flops))
                    if run["inner_steps"] != M:
                        errs.append((sc, arm, M, run["seed"], "inner_steps"))
                    if abs(run["total_lr_dose"] - run["mean_lr"] * sp["test_chunks"] * M) > 1e-6:
                        errs.append((sc, arm, M, run["seed"], "dose_mean_inconsistent"))
                    ratios.append(run["dose_ratio_vs_D"])
                if max(ratios) - min(ratios) > 1e-9:
                    errs.append((sc, arm, M, "dose_ratio_varies_within_cell", min(ratios), max(ratios)))
                m = mean([x["test_bpc"] for x in cell["runs"]])
                if abs(m - cell["mean_test_bpc"]) > 1e-4:
                    errs.append((sc, arm, M, "mean_bpc", m, cell["mean_test_bpc"]))
                md = mean(ratios)
                if abs(md - cell["mean_dose_ratio_vs_D"]) > 1e-6:
                    errs.append((sc, arm, M, "mean_dose_ratio", md, cell["mean_dose_ratio_vs_D"]))
    print(f"- cells checked: {cells}; formula/mean/dose errors: {len(errs)}")
    for e in errs[:10]:
        print("  ERR", e)
    print("- FLOPs: all arms = 6*N*T*M; lr schedules add 0 model FLOPs.")
    print()

    # ---------------- expected dose ratios ----------------
    print("## LR dose ratios vs D (mean over seeds)")
    print()
    print("| scale | M | baseline | dose_const | dose_cos | expected baseline M/M_ref |")
    print("|---|---:|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            vals = [sd[sc]["arms"][arm][str(M)]["mean_dose_ratio_vs_D"] for arm in ARMS]
            print(
                f"| {sc} | {M} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | "
                f"{M / M_REF:.4f} |"
            )
    print()
    print(
        "- Expected: baseline 1/2/4 for M=4/8/16; dose_const exactly 1; "
        "dose_cos ~0.55 (discrete cosine sum) for all M."
    )
    print()

    # ---------------- reproduction gates ----------------
    print("## Gate 1: baseline vs P0b baseline (tolerance 0.005 bpc)")
    print()
    print("| scale | M | P0b baseline | P0c baseline | diff | pass |")
    print("|---|---:|---:|---:|---:|---|")
    gate1_ok = True
    for sc in SCALES:
        for M in MULTS:
            cur = sd[sc]["arms"]["baseline"][str(M)]["mean_test_bpc"]
            ref = p0b_sd[sc]["arms"]["baseline"][str(M)]["mean_test_bpc"]
            diff = cur - ref
            ok = abs(diff) <= 0.005
            gate1_ok = gate1_ok and ok
            print(f"| {sc} | {M} | {ref:.4f} | {cur:.4f} | {diff:+.5f} | {'PASS' if ok else 'FAIL'} |")
    print()
    print(f"Gate 1: {'PASS' if gate1_ok else 'FAIL'}")
    print()

    print("## Gate 2: dose_cos M=4 vs P0b decay M=4 (tolerance 0.005 bpc)")
    print()
    print("| scale | P0b decay M4 | P0c dose_cos M4 | diff | pass |")
    print("|---|---:|---:|---:|---|")
    gate2_ok = True
    for sc in SCALES:
        cur = sd[sc]["arms"]["dose_cos"]["4"]["mean_test_bpc"]
        ref = p0b_sd[sc]["arms"]["decay"]["4"]["mean_test_bpc"]
        diff = cur - ref
        ok = abs(diff) <= 0.005
        gate2_ok = gate2_ok and ok
        print(f"| {sc} | {ref:.4f} | {cur:.4f} | {diff:+.5f} | {'PASS' if ok else 'FAIL'} |")
    print()
    print(f"Gate 2: {'PASS' if gate2_ok else 'FAIL'}")
    print(f"Both gates: {'PASS' if (gate1_ok and gate2_ok) else 'FAIL'}")
    print()

    # ---------------- main bpc table ----------------
    print("## Test bpc by scale, arm, budget (mean±population std over 3 seeds)")
    print()
    print("| scale | M | baseline | dose_const | dose_cos |")
    print("|---|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            vals = [ms([x["test_bpc"] for x in sd[sc]["arms"][arm][str(M)]["runs"]]) for arm in ARMS]
            print(f"| {sc} | {M} | " + " | ".join(vals) + " |")
    print()

    # ---------------- FLOPs table ----------------
    print("## Mean total FLOPs (G = 1e9)")
    print()
    print("| scale | M | baseline | dose_const | dose_cos |")
    print("|---|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            vals = [
                f"{sd[sc]['arms'][arm][str(M)]['mean_total_flops'] / 1e9:.2f}"
                for arm in ARMS
            ]
            print(f"| {sc} | {M} | " + " | ".join(vals) + " |")
    print()

    # ---------------- primary criteria ----------------
    print("## Primary criteria (M=16; fixed lr0_ref; absolute anchor = baseline M4)")
    print(
        "- Delta16 = baseline(M=16) mean - dose(M=16) mean; positive = dose better. "
        "Relative recovery: Delta16 >= 0.2, 3/3 paired seeds improved, dose M16 <= dose M4. "
        "Absolute recovery: relative + dose M16 <= baseline M4."
    )
    print()
    print(
        "| scale | arm | baseline M16 | dose M16 | Delta16 | seeds better | dose M4 | "
        "M16<=M4 | M16<=baseline M4 | status |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---|---|---|")
    status = {}
    for sc in SCALES:
        base16 = sd[sc]["arms"]["baseline"]["16"]
        base4_mean = sd[sc]["arms"]["baseline"]["4"]["mean_test_bpc"]
        by_seed_base = {x["seed"]: x["test_bpc"] for x in base16["runs"]}
        for arm in DOSE_ARMS:
            cell16 = sd[sc]["arms"][arm]["16"]
            cell4 = sd[sc]["arms"][arm]["4"]
            by_seed_arm = {x["seed"]: x["test_bpc"] for x in cell16["runs"]}
            delta = base16["mean_test_bpc"] - cell16["mean_test_bpc"]
            n_better = sum(1 for s in SEEDS if by_seed_arm[s] < by_seed_base[s])
            no_reversal = cell16["mean_test_bpc"] <= cell4["mean_test_bpc"]
            abs_anchor = cell16["mean_test_bpc"] <= base4_mean
            relative = delta >= 0.2 and n_better == 3 and no_reversal
            absolute = relative and abs_anchor
            if absolute:
                st = "ABSOLUTE-RECOVERY"
            elif relative:
                st = "RELATIVE-ONLY"
            elif delta >= 0.2 and n_better == 3:
                st = "POSITIVE-NOT-RECOVERED"
            else:
                st = "NO-SUPPORT"
            status[(sc, arm)] = st
            print(
                f"| {sc} | {arm} | {base16['mean_test_bpc']:.4f} | {cell16['mean_test_bpc']:.4f} | "
                f"{delta:+.4f} | {n_better}/3 | {cell4['mean_test_bpc']:.4f} | "
                f"{'yes' if no_reversal else 'no'} | {'yes' if abs_anchor else 'no'} | **{st}** |"
            )
    print()
    for arm in DOSE_ARMS:
        both = all(status[(sc, arm)] == "ABSOLUTE-RECOVERY" for sc in SCALES)
        any_abs = any(status[(sc, arm)] == "ABSOLUTE-RECOVERY" for sc in SCALES)
        print(
            f"- {arm}: two-scale absolute recovery={'YES' if both else 'no'}; "
            f"any-scale absolute recovery={'yes' if any_abs else 'no'}; "
            f"medium={status[('medium', arm)]}, large={status[('large', arm)]}"
        )
    h_none = not any(
        status[(sc, arm)] == "ABSOLUTE-RECOVERY" for sc in SCALES for arm in DOSE_ARMS
    )
    print(f"- H_none (no absolute recovery in any scale/arm): {'YES' if h_none else 'no'}")
    print()

    # ---------------- secondary: M=8 and schedule comparison ----------------
    print("## Secondary: paired improvements vs baseline at M=8 and M=16")
    print()
    print("| scale | arm | Delta8 | seeds better M8 | Delta16 | seeds better M16 |")
    print("|---|---|---:|---:|---:|---:|")
    for sc in SCALES:
        base8 = sd[sc]["arms"]["baseline"]["8"]
        b8 = {x["seed"]: x["test_bpc"] for x in base8["runs"]}
        base16 = sd[sc]["arms"]["baseline"]["16"]
        b16 = {x["seed"]: x["test_bpc"] for x in base16["runs"]}
        for arm in DOSE_ARMS:
            c8 = sd[sc]["arms"][arm]["8"]
            c16 = sd[sc]["arms"][arm]["16"]
            r8 = {x["seed"]: x["test_bpc"] for x in c8["runs"]}
            r16 = {x["seed"]: x["test_bpc"] for x in c16["runs"]}
            d8 = base8["mean_test_bpc"] - c8["mean_test_bpc"]
            d16 = base16["mean_test_bpc"] - c16["mean_test_bpc"]
            n8 = sum(1 for s in SEEDS if r8[s] < b8[s])
            n16 = sum(1 for s in SEEDS if r16[s] < b16[s])
            print(f"| {sc} | {arm} | {d8:+.4f} | {n8}/3 | {d16:+.4f} | {n16}/3 |")
    print()

    print("## Secondary: dose_cos vs dose_const (same peak lr; different total dose)")
    print()
    print("| scale | M | dose_const | dose_cos | const - cos (positive = cos better) | seeds cos better |")
    print("|---|---:|---:|---:|---:|---:|")
    for sc in SCALES:
        for M in MULTS:
            c = sd[sc]["arms"]["dose_const"][str(M)]
            s = sd[sc]["arms"]["dose_cos"][str(M)]
            by_seed_c = {x["seed"]: x["test_bpc"] for x in c["runs"]}
            by_seed_s = {x["seed"]: x["test_bpc"] for x in s["runs"]}
            diff = c["mean_test_bpc"] - s["mean_test_bpc"]
            n_better = sum(1 for seed in SEEDS if by_seed_s[seed] < by_seed_c[seed])
            print(
                f"| {sc} | {M} | {c['mean_test_bpc']:.4f} | {s['mean_test_bpc']:.4f} | "
                f"{diff:+.4f} | {n_better}/3 |"
            )
    print()
    print(
        "- Note: dose_const total dose = 1.0 D, dose_cos = ~0.55 D; the comparison mixes "
        "schedule shape and dose level and is descriptive only."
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
                f"- {sc} M={M}: best P0c mean = {b:.4f} ({ba}) @ {bf/1e9:.2f}G; "
                f"P0 Offline anchor = {off['mean_test_bpc']:.4f} @ {off['mean_total_flops']/1e9:.2f}G; "
                f"P0b baseline = {p0b_sd[sc]['arms']['baseline'][str(M)]['mean_test_bpc']:.4f}; "
                f"gap to n-gram online {ng_on['test_bpc']:.4f} = {b - ng_on['test_bpc']:+.4f} bpc; "
                f"FLOPs ratio vs n-gram online = {bf / ng_on['total_flops']:.0f}x"
            )
    print()
    print(
        f"- Overall best P0c mean: {best_overall[0]:.4f} bpc ({best_overall[2]}, "
        f"{best_overall[1]} M={best_overall[3]}) @ {best_overall[4]/1e9:.2f}G; "
        f"n-gram online {ng_on['test_bpc']:.4f} @ {ng_on['total_flops']:,}; "
        f"any P0c condition <= n-gram online? "
        f"{'yes' if best_overall[0] <= ng_on['test_bpc'] else 'no'}."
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
                vals = "/".join(
                    f"{x['test_bpc']:.4f}" for x in sorted(rs, key=lambda x: x["seed"])
                )
                print(f"| {M} | {arm} | {vals} |")
        print()


if __name__ == "__main__":
    main()

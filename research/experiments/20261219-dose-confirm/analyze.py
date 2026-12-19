# -*- coding: utf-8 -*-
"""Read-only analysis for P0d (20261219-dose-confirm).

Prints a markdown summary to stdout; verifies pre-registered gates, accounting
and criteria from raw.json. Exit code 0 on success (errors are printed and
causing exit 1 at the end).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = HERE / "raw.json"

SCALES = ("small", "medium", "large")
SCHEDULES = ("const", "cos")
MULTS = (4, 16)
SEEDS = (0, 1, 2)
LR_GRID = (3e-4, 7.5e-4, 1.5e-3, 3e-3, 6e-3, 1e-2)
OFFLINE_LR_GRID = (1e-3, 2e-3, 4e-3)
EXPECTED_PARAMS = {"small": 104376, "medium": 237288, "large": 460200}
NEW_CHARS = {"train": 74253, "val": 13727, "test": 12190}
NEW_CHUNKS = {"train": 1160, "val": 214, "test": 190}
NEW_TARGET = {"train": 74240, "val": 13696, "test": 12160}
LEGACY_CHUNKS = {"train": 1133, "val": 237, "test": 194}
LEGACY_TARGET = {"train": 72512, "val": 15168, "test": 12416}
DATA_SHA = "dd0f23a88e2cae217e9c2471ba9fe6db8a0e6ac66c3cd7dc1f5c4c298508a1a9"
T_TEST = 12160
T_VAL = 13696
TEST_CHUNKS = 190
VAL_CHUNKS = 214
UNIFORM = math.log2(2472)

r = json.loads(RAW.read_text(encoding="utf-8"))
errors: list[str] = []
checks = 0


def chk(ok: bool, msg: str) -> None:
    global checks
    checks += 1
    if not ok:
        errors.append(msg)


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


def pstd(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def cos_factor(s: int, S: int) -> float:
    frac = s / (S - 1) if S > 1 else 0.0
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))


def expected_lr_dose(schedule: str, lr: float, S: int) -> float:
    if schedule == "const":
        return lr * S
    return lr * sum(cos_factor(s, S) for s in range(S))


cfg = r["config"]
data = r["data"]
params = {sc: int(cfg["scales"][sc]["params"]) for sc in SCALES}

print("# P0d analysis (read-only)")
print()
print(f"- experiment={r['experiment']} date={r['date']} env={r['env']}")
print(
    f"- data: chars={data['chars']} vocab={data['vocab']} sha256={data['sha256'][:16]}... "
    f"paragraphs={data['paragraphs']}"
)
sp_new = r["split"]["new"]
sp_old = r["split"]["legacy"]
print(
    f"- split new seed={cfg['split_seed']}: chars={sp_new['chars']} chunks={sp_new['chunks']} "
    f"target={sp_new['target_chars']}"
)
print(
    f"- split legacy seed={cfg['legacy_split_seed']}: chars={sp_old['chars']} "
    f"chunks={sp_old['chunks']} target={sp_old['target_chars']}"
)
print(f"- uniform_bpc={UNIFORM:.4f}; wall_sec_total={r['wall_sec_total']}")
print(f"- lr_grid={list(LR_GRID)}; fixed_lr={cfg['fixed_lr']}; mults={list(MULTS)}")
print()

# ---------------- structure / data / config checks ----------------
chk(data["sha256"] == DATA_SHA, "data sha256 mismatch")
chk(data["chars"] == 100175 and data["vocab"] == 2472 and data["paragraphs"] == 507, "data meta mismatch")
chk(sp_new["chars"] == NEW_CHARS, ("new split chars", sp_new["chars"]))
chk(sp_new["chunks"] == NEW_CHUNKS, ("new split chunks", sp_new["chunks"]))
chk(sp_new["target_chars"] == NEW_TARGET, ("new split target", sp_new["target_chars"]))
chk(sp_old["chars"] == {"train": 72529, "val": 15176, "test": 12465}, ("legacy split chars", sp_old["chars"]))
chk(sp_old["chunks"] == LEGACY_CHUNKS, ("legacy split chunks", sp_old["chunks"]))
chk(sp_old["target_chars"] == LEGACY_TARGET, ("legacy split target", sp_old["target_chars"]))
chk(params == EXPECTED_PARAMS, ("params", params))
chk([float(x) for x in cfg["lr_grid"]] == list(LR_GRID), "lr_grid mismatch")
chk([float(x) for x in cfg["offline_lr_grid"]] == list(OFFLINE_LR_GRID), "offline grid mismatch")

# ---------------- gates ----------------
print("## Gates")
print()
print("| gate | scale | M | lr | ref | mean test bpc | diff | verdict |")
print("|---|---|---:|---:|---:|---:|---:|---|")
gate_ok = True
for gname in ("G1", "G2"):
    g = r["gates"][gname]
    runs = g["runs"]
    chk(len(runs) == 3 and [x["seed"] for x in runs] == list(SEEDS), (gname, "seeds"))
    mean_bpc = sum(x["bpc"] for x in runs) / len(runs)
    chk(close(mean_bpc, g["mean_test_bpc"], 1e-9), (gname, "mean mismatch", mean_bpc, g["mean_test_bpc"]))
    chk(close(g["diff"], round(mean_bpc - g["ref"], 6), 1e-9), (gname, "diff mismatch"))
    chk(abs(mean_bpc - g["ref"]) <= g["tolerance"] and g["pass"] is True, (gname, "gate not passed"))
    for x in runs:
        chk(x["stream"] == "legacy_test" and x["chars"] == LEGACY_TARGET["test"], (gname, "stream"))
        chk(
            x["total_flops"] == 6 * params[g["scale"]] * g["M"] * x["chars"],
            (gname, "flops", x["seed"]),
        )
        dose_exp = expected_lr_dose("const", g["lr"], LEGACY_CHUNKS["test"] * g["M"])
        chk(close(x["total_lr_dose"], dose_exp, 1e-6), (gname, "dose", x["seed"]))
    gate_ok = gate_ok and bool(g["pass"])
    print(
        f"| {gname} | {g['scale']} | {g['M']} | {g['lr']:.1e} | {g['ref']:.4f} | "
        f"{g['mean_test_bpc']:.5f} | {g['diff']:+.6f} | {'PASS' if g['pass'] else 'FAIL'} |"
    )
print()
print(f"- gates: {'PASS (2/2, bit-level expected)' if gate_ok else 'FAIL'}; tolerance={cfg['gate_refs']['tolerance']}")
print()

if not gate_ok or "ngram" not in r or "online" not in r:
    print("GATE OR STRUCTURE FAILURE: stopping interpretation.")
    print(f"accounting checks={checks} errors={len(errors)}")
    for e in errors[:30]:
        print("ERR", e)
    sys.exit(1)

# ---------------- ngram ----------------
ng = r["ngram"]
ng_train_chars = NEW_CHARS["train"] - 5
ng_test_chars = NEW_CHARS["test"] - 5
chk(ng["online"]["test_chars"] == ng_test_chars, "ngram online chars")
chk(ng["frozen"]["test_chars"] == ng_test_chars, "ngram frozen chars")
chk(
    ng["online"]["total_flops"] == (ng_train_chars + ng_test_chars) * 75,
    ("ngram online flops", ng["online"]["total_flops"]),
)
chk(
    ng["frozen"]["total_flops"] == ng_train_chars * 75 + ng_test_chars * 40,
    ("ngram frozen flops", ng["frozen"]["total_flops"]),
)
chk(len(ng["sweep"]) == 12, "ngram sweep size")

# ---------------- offline ----------------
offline = r["offline"]
for sc in SCALES:
    for M in MULTS:
        cell = offline[sc][str(M)]
        sel = cell["val_selection"]
        sweep = sel["sweep"]
        chk([float(x["lr"]) for x in sweep] == list(OFFLINE_LR_GRID), ("offline sweep lrs", sc, M))
        best = min(sweep, key=lambda x: (x["val_bpc_raw"], x["lr"]))
        chk(float(sel["lr"]) == float(best["lr"]), ("offline selection", sc, M, sel["lr"], best["lr"]))
        chk(close(float(sel["val_bpc"]), float(best["val_bpc"]), 1e-9), ("offline sel val", sc, M))
        for entry in sweep:
            flops_exp = 6 * params[sc] * entry["processed_chars"] + 2 * params[sc] * T_VAL
            chk(entry["total_flops"] == flops_exp, ("offline val flops", sc, M, entry["lr"]))
        runs = cell["runs"]
        chk(len(runs) == 3 and [x["seed"] for x in runs] == list(SEEDS), ("offline seeds", sc, M))
        for x in runs:
            flops_exp = 6 * params[sc] * x["processed_chars"] + 2 * params[sc] * T_TEST
            chk(x["total_flops"] == flops_exp, ("offline test flops", sc, M, x["seed"]))
            chk(abs(float(x["lr"]) - float(sel["lr"])) < 1e-12, ("offline test lr", sc, M, x["seed"]))
        mean_bpc = sum(x["test_bpc"] for x in runs) / len(runs)
        mean_flops = sum(x["total_flops"] for x in runs) / len(runs)
        chk(close(mean_bpc, cell["mean_test_bpc"], 1e-9), ("offline mean", sc, M))
        chk(cell["mean_total_flops"] == int(mean_flops), ("offline mean flops", sc, M))
        chk(cell["mean_test_bpc"] < UNIFORM, ("offline sanity < uniform", sc, M, cell["mean_test_bpc"]))

# ---------------- online fixed / tuning / tuned ----------------
online = r["online"]
fixed = online["fixed"]
tuning = online["tuning"]
tuned = online["tuned_test"]

for sc in SCALES:
    for M in MULTS:
        cell = fixed[sc][str(M)]
        runs = cell["runs"]
        S = TEST_CHUNKS * M
        chk(len(runs) == 3 and [x["seed"] for x in runs] == list(SEEDS), ("fixed seeds", sc, M))
        for x in runs:
            chk(x["stream"] == "test_new" and x["chars"] == T_TEST, ("fixed stream", sc, M))
            chk(x["M"] == M and x["schedule"] == "const", ("fixed meta", sc, M))
            chk(close(float(x["lr"]), float(cfg["fixed_lr"]), 1e-12), ("fixed lr", sc, M))
            chk(x["total_flops"] == 6 * params[sc] * M * T_TEST, ("fixed flops", sc, M, x["seed"]))
            chk(close(x["total_lr_dose"], expected_lr_dose("const", x["lr"], S), 1e-6), ("fixed dose", sc, M))
            chk(close(x["lr_start"], x["lr"]) and close(x["lr_end"], x["lr"]) and close(x["lr_peak"], x["lr"]), ("fixed lr bounds", sc, M))
            chk(x["gradient_steps"] == S, ("fixed steps", sc, M))
        mean_bpc = sum(x["bpc"] for x in runs) / len(runs)
        mean_flops = sum(x["total_flops"] for x in runs) / len(runs)
        chk(close(mean_bpc, cell["mean_test_bpc"], 1e-9), ("fixed mean", sc, M))
        chk(cell["mean_total_flops"] == int(mean_flops), ("fixed mean flops", sc, M))

for sc in SCALES:
    for sch in SCHEDULES:
        for M in MULTS:
            tune = tuning[sc][sch][str(M)]
            S_val = VAL_CHUNKS * M
            sweep = tune["sweep"]
            chk([float(x["lr"]) for x in sweep] == list(LR_GRID), ("tune sweep lrs", sc, sch, M))
            chk(tune["tune_runs"] == len(LR_GRID), ("tune runs", sc, sch, M))
            best = min(sweep, key=lambda x: (x["val_bpc_raw"], x["lr"]))
            chk(float(tune["selected_lr"]) == float(best["lr"]), ("tune selection", sc, sch, M, tune["selected_lr"], best["lr"]))
            chk(close(float(tune["selected_val_bpc"]), float(best["val_bpc"]), 1e-9), ("tune selected val", sc, sch, M))
            for entry in sweep:
                chk(entry["total_flops"] == 6 * params[sc] * M * T_VAL, ("tune flops", sc, sch, M, entry["lr"]))
                dose_exp = expected_lr_dose(sch, entry["lr"], S_val)
                chk(close(entry["total_lr_dose"], dose_exp, 1e-5), ("tune dose", sc, sch, M, entry["lr"], entry["total_lr_dose"], dose_exp))
            chk(tune["tune_flops_total"] == sum(x["total_flops"] for x in sweep), ("tune total flops", sc, sch, M))

            tcell = tuned[sc][sch][str(M)]
            chk(float(tcell["lr"]) == float(tune["selected_lr"]), ("tuned lr != selected", sc, sch, M))
            runs = tcell["runs"]
            S = TEST_CHUNKS * M
            chk(len(runs) == 3 and [x["seed"] for x in runs] == list(SEEDS), ("tuned seeds", sc, sch, M))
            for x in runs:
                chk(x["stream"] == "test_new" and x["chars"] == T_TEST, ("tuned stream", sc, sch, M))
                chk(x["M"] == M and x["schedule"] == sch, ("tuned meta", sc, sch, M))
                chk(close(float(x["lr"]), float(tcell["lr"]), 1e-12), ("tuned lr run", sc, sch, M))
                chk(x["total_flops"] == 6 * params[sc] * M * T_TEST, ("tuned flops", sc, sch, M, x["seed"]))
                dose_exp = expected_lr_dose(sch, x["lr"], S)
                chk(close(x["total_lr_dose"], dose_exp, 1e-5), ("tuned dose", sc, sch, M, x["seed"], x["total_lr_dose"], dose_exp))
                chk(close(x["lr_start"], x["lr"], 1e-12), ("tuned lr start", sc, sch, M))
                end_exp = x["lr"] if sch == "const" else 0.1 * x["lr"]
                chk(close(x["lr_end"], end_exp, 1e-12), ("tuned lr end", sc, sch, M))
                chk(close(x["lr_peak"], x["lr"], 1e-12), ("tuned lr peak", sc, sch, M))
                chk(x["gradient_steps"] == S, ("tuned steps", sc, sch, M))
            mean_bpc = sum(x["bpc"] for x in runs) / len(runs)
            mean_flops = sum(x["total_flops"] for x in runs) / len(runs)
            chk(close(mean_bpc, tcell["mean_test_bpc"], 1e-9), ("tuned mean", sc, sch, M))
            chk(tcell["mean_total_flops"] == int(mean_flops), ("tuned mean flops", sc, sch, M))

print("## Accounting and selection checks")
print()
print(f"- checks performed: {checks}; errors: {len(errors)}")
print("- all neural FLOPs: test stream 6*N*M*T_test; val candidate 6*N*M*T_val; lr schedules add 0 model FLOPs")
print()

# ---------------- main tables ----------------
print("## Val-selected LR and val bpc")
print()
print("| scale | schedule | M=4 lr* / val bpc | M=16 lr* / val bpc | lr*(16) < lr*(4) | lr ratio lr*(4)/lr*(16) |")
print("|---|---|---|---|---|---|")
lr_scale_hits = 0
lr_scale_total = 0
for sc in SCALES:
    for sch in SCHEDULES:
        lr4 = float(tuning[sc][sch]["4"]["selected_lr"])
        lr16 = float(tuning[sc][sch]["16"]["selected_lr"])
        v4 = float(tuning[sc][sch]["4"]["selected_val_bpc"])
        v16 = float(tuning[sc][sch]["16"]["selected_val_bpc"])
        lower = lr16 < lr4
        lr_scale_hits += int(lower)
        lr_scale_total += 1
        ratio = (lr4 / lr16) if lr16 > 0 else float("inf")
        print(
            f"| {sc} | {sch} | {lr4:g} / {v4:.4f} | {lr16:g} / {v16:.4f} | "
            f"{'yes' if lower else 'NO'} | {ratio:.2f}× |"
        )
print()
print(f"- H_lr_scale: {lr_scale_hits}/{lr_scale_total} cells have lr*(M=16) < lr*(M=4) -> "
      f"{'SUPPORTED' if lr_scale_hits == lr_scale_total else ('PARTIAL' if lr_scale_hits > 0 else 'NOT SUPPORTED')}")
print()

print("## New-split test bpc (3-seed mean ± population std)")
print()
print("| scale | M | fixed lr=3e-3 | const (val-tuned) | cos (val-tuned) |")
print("|---|---:|---:|---:|---:|")
for sc in SCALES:
    for M in MULTS:
        fcell = fixed[sc][str(M)]
        parts = [f"{fcell['mean_test_bpc']:.4f}±{pstd([x['bpc'] for x in fcell['runs']]):.4f}"]
        for sch in SCHEDULES:
            tcell = tuned[sc][sch][str(M)]
            parts.append(f"{tcell['mean_test_bpc']:.4f}±{pstd([x['bpc'] for x in tcell['runs']]):.4f}")
        print(f"| {sc} | {M} | " + " | ".join(parts) + " |")
print()

# fixed collapse recurrence
print("## Fixed-lr collapse on new split (descriptive)")
print()
print("| scale | fixed M=4 | fixed M=16 | M16 − M4 | direction |")
print("|---|---:|---:|---:|---|")
for sc in SCALES:
    b4 = fixed[sc]["4"]["mean_test_bpc"]
    b16 = fixed[sc]["16"]["mean_test_bpc"]
    d = b16 - b4
    print(f"| {sc} | {b4:.4f} | {b16:.4f} | {d:+.4f} | {'collapse (M16 worse)' if d > 0 else 'no collapse'} |")
print()

# primary criteria
print("## Primary criteria (H_recovery): per (scale, schedule)")
print()
print("| scale | schedule | B16 | T16 | Δ16 | seeds improved | T4 | T16≤T4 | T16≤B4 | status |")
print("|---|---|---:|---:|---:|---:|---:|---|---|---|")
cell_status = {}
for sc in SCALES:
    B4 = fixed[sc]["4"]["mean_test_bpc"]
    B16 = fixed[sc]["16"]["mean_test_bpc"]
    b16_by_seed = {x["seed"]: x["bpc"] for x in fixed[sc]["16"]["runs"]}
    for sch in SCHEDULES:
        c4 = tuned[sc][sch]["4"]
        c16 = tuned[sc][sch]["16"]
        T4 = c4["mean_test_bpc"]
        T16 = c16["mean_test_bpc"]
        delta = B16 - T16
        t16_by_seed = {x["seed"]: x["bpc"] for x in c16["runs"]}
        improved = sum(1 for s in SEEDS if t16_by_seed[s] < b16_by_seed[s])
        no_rev = T16 <= T4
        abs_anchor = T16 <= B4
        positive = delta >= 0.2 and improved == 3
        relative = positive and no_rev
        absolute = relative and abs_anchor
        if absolute:
            status = "ABSOLUTE-RECOVERY"
        elif relative:
            status = "RELATIVE-ONLY"
        elif positive:
            status = "POSITIVE-NOT-RECOVERED"
        else:
            status = "NO-SUPPORT"
        cell_status[(sc, sch)] = status
        print(
            f"| {sc} | {sch} | {B16:.4f} | {T16:.4f} | {delta:+.4f} | {improved}/3 | {T4:.4f} | "
            f"{'yes' if no_rev else 'no'} | {'yes' if abs_anchor else 'no'} | {status} |"
        )
abs_cells = sum(1 for v in cell_status.values() if v == "ABSOLUTE-RECOVERY")
overall = "CONFIRMED" if abs_cells == 6 else ("PARTIAL" if abs_cells > 0 else "NOT-CONFIRMED")
print()
print(f"- ABSOLUTE-RECOVERY cells: {abs_cells}/6 -> confirmation status: **{overall}**")
print(f"- H_recovery: {'SUPPORTED' if overall == 'CONFIRMED' else 'NOT SUPPORTED (' + overall + ')'}")
print()

# ---------------- Offline / ngram comparison ----------------
print("## Val-tuned online vs same-split matched-budget Offline and n-gram")
print()
ng_on_bpc = ng["online"]["test_bpc"]
ng_on_flops = ng["online"]["total_flops"]
ng_fr_bpc = ng["frozen"]["test_bpc"]
ng_fr_flops = ng["frozen"]["total_flops"]
print(
    f"- n-gram selected={ng['selected']}; online {ng_on_bpc:.4f} bpc @ {ng_on_flops:,} FLOPs; "
    f"frozen {ng_fr_bpc:.4f} bpc @ {ng_fr_flops:,} FLOPs"
)
print()
print("| scale | M | best tuned (schedule, lr*) | tuned bpc | test FLOPs | Offline bpc | Offline FLOPs | tuned − Offline | FLOPs ratio tuned/Offline | tuned − ngram online | FLOPs ratio tuned/ngram |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
offline_better_at_16 = 0
for sc in SCALES:
    for M in MULTS:
        cands = []
        for sch in SCHEDULES:
            tcell = tuned[sc][sch][str(M)]
            cands.append((tcell["mean_test_bpc"], sch, float(tcell["lr"]), tcell["mean_total_flops"]))
        best_bpc, best_sch, best_lr, best_flops = min(cands)
        off = offline[sc][str(M)]
        off_bpc = off["mean_test_bpc"]
        off_flops = off["mean_total_flops"]
        gap_off = best_bpc - off_bpc
        gap_ng = best_bpc - ng_on_bpc
        if M == 16 and best_bpc < off_bpc:
            offline_better_at_16 += 1
        print(
            f"| {sc} | {M} | {best_sch} (lr*={best_lr:g}) | {best_bpc:.4f} | {best_flops/1e9:.2f}G | "
            f"{off_bpc:.4f} | {off_flops/1e9:.2f}G | {gap_off:+.4f} | {best_flops/off_flops:.3f}× | "
            f"{gap_ng:+.4f} | {best_flops/ng_on_flops:,.0f}× |"
        )
print()
print(
    f"- At M=16, best val-tuned online beats same-split matched-budget Offline on "
    f"{offline_better_at_16}/3 scales."
)
print(
    "- Claim rule: only if 3/3 scales beat Offline at M=16 may we claim online superiority at M=16; "
    f"result: {'3/3' if offline_better_at_16 == 3 else 'NOT MET (' + str(offline_better_at_16) + '/3)'}."
)
print()

# overall best neural vs ngram
all_cells = []
for sc in SCALES:
    for M in MULTS:
        fc = fixed[sc][str(M)]
        all_cells.append((fc["mean_test_bpc"], f"fixed {sc} M={M}", fc["mean_total_flops"]))
        oc = offline[sc][str(M)]
        all_cells.append((oc["mean_test_bpc"], f"Offline {sc} M={M}", oc["mean_total_flops"]))
        for sch in SCHEDULES:
            tc = tuned[sc][sch][str(M)]
            all_cells.append((tc["mean_test_bpc"], f"tuned {sch} {sc} M={M}", tc["mean_total_flops"]))
best_neural = min(all_cells)
beats_ng = [c for c in all_cells if c[0] <= ng_on_bpc]
print(
    f"- Best neural condition on new split: {best_neural[1]} = {best_neural[0]:.4f} bpc @ "
    f"{best_neural[2]/1e9:.2f}G; gap vs n-gram online = {best_neural[0] - ng_on_bpc:+.4f} bpc; "
    f"FLOPs ratio = {best_neural[2]/ng_on_flops:,.0f}×"
)
print(f"- Neural conditions with bpc ≤ n-gram online: {len(beats_ng)} (out of {len(all_cells)} neural cells)")
print()

# ---------------- tuning cost disclosure ----------------
total_tune_flops = 0
total_tuned_test_flops = 0
total_fixed_test_flops = 0
for sc in SCALES:
    for sch in SCHEDULES:
        for M in MULTS:
            total_tune_flops += tuning[sc][sch][str(M)]["tune_flops_total"]
            for x in tuned[sc][sch][str(M)]["runs"]:
                total_tuned_test_flops += x["total_flops"]
    for M in MULTS:
        for x in fixed[sc][str(M)]["runs"]:
            total_fixed_test_flops += x["total_flops"]
print("## Tuning FLOPs disclosure")
print()
print(f"- {3*2*2*len(LR_GRID)} val candidate runs total FLOPs = {total_tune_flops:,} ({total_tune_flops/1e9:.2f}G)")
print(f"- 36 tuned test runs total FLOPs = {total_tuned_test_flops:,} ({total_tuned_test_flops/1e9:.2f}G)")
print(f"- 18 fixed test runs total FLOPs = {total_fixed_test_flops:,} ({total_fixed_test_flops/1e9:.2f}G)")
print(
    f"- tuning / tuned-test ratio = {total_tune_flops/total_tuned_test_flops:.2f}×; "
    f"search-inclusive tuned total = {(total_tune_flops + total_tuned_test_flops):,} FLOPs"
)
print(f"- Per (scale, schedule, M) tune FLOPs ({len(LR_GRID)} val candidates):")
for sc in SCALES:
    for sch in SCHEDULES:
        for M in MULTS:
            t = tuning[sc][sch][str(M)]["tune_flops_total"]
            one = tuned[sc][sch][str(M)]["runs"][0]["total_flops"]
            print(
                f"  - {sc} {sch} M={M}: tune={t/1e9:.2f}G ({len(LR_GRID)}×; one test run={one/1e9:.2f}G; "
                f"tune/3-test-runs={t/(3*one):.2f}×)"
            )
print()

# ---------------- appendix: val sweep & per-seed ----------------
print("## Appendix: val sweep bpc (const | cos)")
print()
print("| scale | M | lr | const val bpc | cos val bpc |")
print("|---|---:|---:|---:|---:|")
for sc in SCALES:
    for M in MULTS:
        for i, lr in enumerate(LR_GRID):
            v_const = tuning[sc]["const"][str(M)]["sweep"][i]["val_bpc"]
            v_cos = tuning[sc]["cos"][str(M)]["sweep"][i]["val_bpc"]
            print(f"| {sc} | {M} | {lr:g} | {v_const:.4f} | {v_cos:.4f} |")
print()

print("## Appendix: per-seed test bpc (seed0/seed1/seed2)")
print()
print("| scale | M | arm | seed0 / seed1 / seed2 |")
print("|---|---:|---|---|")
for sc in SCALES:
    for M in MULTS:
        for arm, cell in (
            ("fixed", fixed[sc][str(M)]),
            ("const", tuned[sc]["const"][str(M)]),
            ("cos", tuned[sc]["cos"][str(M)]),
            ("offline", offline[sc][str(M)]),
        ):
            by_seed = {x["seed"]: x.get("bpc", x.get("test_bpc")) for x in cell["runs"]}
            vals = "/".join(f"{by_seed[s]:.4f}" for s in SEEDS)
            print(f"| {sc} | {M} | {arm} | {vals} |")
print()

print("## Summary")
print()
print(f"- gates: {'PASS' if gate_ok else 'FAIL'}; accounting errors: {len(errors)}")
print(f"- H_recovery: {overall} ({abs_cells}/6 ABSOLUTE-RECOVERY)")
print(
    f"- H_lr_scale: {lr_scale_hits}/6 ({'SUPPORTED' if lr_scale_hits == 6 else 'not fully supported'})"
)
print(f"- best neural {best_neural[0]:.4f} bpc vs n-gram online {ng_on_bpc:.4f} bpc (gap {best_neural[0]-ng_on_bpc:+.4f})")
print()
print(f"TOTAL_ERRORS={len(errors)}")
for e in errors[:40]:
    print("ERR", e)
if errors:
    sys.exit(1)

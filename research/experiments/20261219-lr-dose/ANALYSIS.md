# P0c analysis (read-only)

- experiment=20261219-lr-dose date=2026-12-19 env={'python': '3.14.7', 'torch': '2.13.0+cpu', 'threads': 16, 'device': 'cpu'}
- data: chars=100175 vocab=2472 sha256=dd0f23a88e2cae21... split_seed=20261218
- split chars: train=72529 val=15176 test=12465; chunks: train=1133 val=237 test=194; T=12416; uniform_bpc=11.2715
- lr0_ref=0.003 (fixed; no tuning), m_ref=4, D=lr0_ref * test_chunks * m_ref
- wall_sec_total=1515.3
- P0 n-gram reference: online 6.7531 bpc @ 6,373,800 FLOPs; frozen 7.0739 bpc @ 5,937,700 FLOPs

## Accounting checks
- cells checked: 18; formula/mean/dose errors: 0
- FLOPs: all arms = 6*N*T*M; lr schedules add 0 model FLOPs.

## LR dose ratios vs D (mean over seeds)

| scale | M | baseline | dose_const | dose_cos | expected baseline M/M_ref |
|---|---:|---:|---:|---:|---:|
| medium | 4 | 1.0000 | 1.0000 | 0.5500 | 1.0000 |
| medium | 8 | 2.0000 | 1.0000 | 0.5500 | 2.0000 |
| medium | 16 | 4.0000 | 1.0000 | 0.5500 | 4.0000 |
| large | 4 | 1.0000 | 1.0000 | 0.5500 | 1.0000 |
| large | 8 | 2.0000 | 1.0000 | 0.5500 | 2.0000 |
| large | 16 | 4.0000 | 1.0000 | 0.5500 | 4.0000 |

- Expected: baseline 1/2/4 for M=4/8/16; dose_const exactly 1; dose_cos ~0.55 (discrete cosine sum) for all M.

## Gate 1: baseline vs P0b baseline (tolerance 0.005 bpc)

| scale | M | P0b baseline | P0c baseline | diff | pass |
|---|---:|---:|---:|---:|---|
| medium | 4 | 8.8855 | 8.8855 | +0.00000 | PASS |
| medium | 8 | 8.9656 | 8.9656 | +0.00000 | PASS |
| medium | 16 | 9.9198 | 9.9198 | +0.00000 | PASS |
| large | 4 | 8.7993 | 8.7993 | +0.00000 | PASS |
| large | 8 | 9.4295 | 9.4295 | +0.00000 | PASS |
| large | 16 | 10.9214 | 10.9214 | +0.00000 | PASS |

Gate 1: PASS

## Gate 2: dose_cos M=4 vs P0b decay M=4 (tolerance 0.005 bpc)

| scale | P0b decay M4 | P0c dose_cos M4 | diff | pass |
|---|---:|---:|---:|---|
| medium | 8.9864 | 8.9864 | +0.00000 | PASS |
| large | 8.8270 | 8.8270 | +0.00000 | PASS |

Gate 2: PASS
Both gates: PASS

## Test bpc by scale, arm, budget (mean±population std over 3 seeds)

| scale | M | baseline | dose_const | dose_cos |
|---|---:|---:|---:|---:|
| medium | 4 | 8.8855±0.0114 | 8.8855±0.0114 | 8.9864±0.0103 |
| medium | 8 | 8.9656±0.0120 | 8.7767±0.0113 | 8.8879±0.0065 |
| medium | 16 | 9.9198±0.0193 | 8.7177±0.0120 | 8.8426±0.0053 |
| large | 4 | 8.7993±0.0165 | 8.7993±0.0165 | 8.8270±0.0177 |
| large | 8 | 9.4295±0.0144 | 8.7433±0.0052 | 8.7410±0.0024 |
| large | 16 | 10.9214±0.0511 | 8.7672±0.0132 | 8.7346±0.0128 |

## Mean total FLOPs (G = 1e9)

| scale | M | baseline | dose_const | dose_cos |
|---|---:|---:|---:|---:|
| medium | 4 | 70.71 | 70.71 | 70.71 |
| medium | 8 | 141.42 | 141.42 | 141.42 |
| medium | 16 | 282.83 | 282.83 | 282.83 |
| large | 4 | 137.13 | 137.13 | 137.13 |
| large | 8 | 274.26 | 274.26 | 274.26 |
| large | 16 | 548.53 | 548.53 | 548.53 |

## Primary criteria (M=16; fixed lr0_ref; absolute anchor = baseline M4)
- Delta16 = baseline(M=16) mean - dose(M=16) mean; positive = dose better. Relative recovery: Delta16 >= 0.2, 3/3 paired seeds improved, dose M16 <= dose M4. Absolute recovery: relative + dose M16 <= baseline M4.

| scale | arm | baseline M16 | dose M16 | Delta16 | seeds better | dose M4 | M16<=M4 | M16<=baseline M4 | status |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| medium | dose_const | 9.9198 | 8.7177 | +1.2020 | 3/3 | 8.8855 | yes | yes | **ABSOLUTE-RECOVERY** |
| medium | dose_cos | 9.9198 | 8.8426 | +1.0772 | 3/3 | 8.9864 | yes | yes | **ABSOLUTE-RECOVERY** |
| large | dose_const | 10.9214 | 8.7672 | +2.1542 | 3/3 | 8.7993 | yes | yes | **ABSOLUTE-RECOVERY** |
| large | dose_cos | 10.9214 | 8.7346 | +2.1868 | 3/3 | 8.8270 | yes | yes | **ABSOLUTE-RECOVERY** |

- dose_const: two-scale absolute recovery=YES; any-scale absolute recovery=yes; medium=ABSOLUTE-RECOVERY, large=ABSOLUTE-RECOVERY
- dose_cos: two-scale absolute recovery=YES; any-scale absolute recovery=yes; medium=ABSOLUTE-RECOVERY, large=ABSOLUTE-RECOVERY
- H_none (no absolute recovery in any scale/arm): no

## Secondary: paired improvements vs baseline at M=8 and M=16

| scale | arm | Delta8 | seeds better M8 | Delta16 | seeds better M16 |
|---|---|---:|---:|---:|---:|
| medium | dose_const | +0.1890 | 3/3 | +1.2020 | 3/3 |
| medium | dose_cos | +0.0777 | 3/3 | +1.0772 | 3/3 |
| large | dose_const | +0.6862 | 3/3 | +2.1542 | 3/3 |
| large | dose_cos | +0.6885 | 3/3 | +2.1868 | 3/3 |

## Secondary: dose_cos vs dose_const (same peak lr; different total dose)

| scale | M | dose_const | dose_cos | const - cos (positive = cos better) | seeds cos better |
|---|---:|---:|---:|---:|---:|
| medium | 4 | 8.8855 | 8.9864 | -0.1009 | 0/3 |
| medium | 8 | 8.7767 | 8.8879 | -0.1112 | 0/3 |
| medium | 16 | 8.7177 | 8.8426 | -0.1249 | 0/3 |
| large | 4 | 8.7993 | 8.8270 | -0.0277 | 0/3 |
| large | 8 | 8.7433 | 8.7410 | +0.0023 | 2/3 |
| large | 16 | 8.7672 | 8.7346 | +0.0326 | 3/3 |

- Note: dose_const total dose = 1.0 D, dose_cos = ~0.55 D; the comparison mixes schedule shape and dose level and is descriptive only.

## Reference comparison (P0 Offline anchors and n-gram)

- medium M=4: best P0c mean = 8.8855 (baseline) @ 70.71G; P0 Offline anchor = 9.1708 @ 78.79G; P0b baseline = 8.8855; gap to n-gram online 6.7531 = +2.1324 bpc; FLOPs ratio vs n-gram online = 11094x
- medium M=8: best P0c mean = 8.7767 (dose_const) @ 141.42G; P0 Offline anchor = 8.9501 @ 149.95G; P0b baseline = 8.9656; gap to n-gram online 6.7531 = +2.0235 bpc; FLOPs ratio vs n-gram online = 22187x
- medium M=16: best P0c mean = 8.7177 (dose_const) @ 282.83G; P0 Offline anchor = 8.4601 @ 291.09G; P0b baseline = 9.9198; gap to n-gram online 6.7531 = +1.9646 bpc; FLOPs ratio vs n-gram online = 44374x
- large M=4: best P0c mean = 8.7993 (baseline) @ 137.13G; P0 Offline anchor = 9.0455 @ 152.80G; P0b baseline = 8.7993; gap to n-gram online 6.7531 = +2.0461 bpc; FLOPs ratio vs n-gram online = 21515x
- large M=8: best P0c mean = 8.7410 (dose_cos) @ 274.26G; P0 Offline anchor = 8.6048 @ 290.82G; P0b baseline = 9.4295; gap to n-gram online 6.7531 = +1.9878 bpc; FLOPs ratio vs n-gram online = 43030x
- large M=16: best P0c mean = 8.7346 (dose_cos) @ 548.53G; P0 Offline anchor = 7.9399 @ 564.55G; P0b baseline = 10.9214; gap to n-gram online 6.7531 = +1.9814 bpc; FLOPs ratio vs n-gram online = 86060x

- Overall best P0c mean: 8.7177 bpc (dose_const, medium M=16) @ 282.83G; n-gram online 6.7531 @ 6,373,800; any P0c condition <= n-gram online? no.

## Per-seed appendix (seed 0/1/2 test bpc)

**medium**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8871/8.8986/8.8709 |
| 4 | dose_const | 8.8871/8.8986/8.8709 |
| 4 | dose_cos | 8.9854/8.9995/8.9744 |
| 8 | baseline | 8.9489/8.9765/8.9714 |
| 8 | dose_const | 8.7894/8.7787/8.7620 |
| 8 | dose_cos | 8.8953/8.8890/8.8795 |
| 16 | baseline | 9.8971/9.9178/9.9443 |
| 16 | dose_const | 8.7078/8.7345/8.7108 |
| 16 | dose_cos | 8.8383/8.8501/8.8393 |

**large**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8133/8.7760/8.8086 |
| 4 | dose_const | 8.8133/8.7760/8.8086 |
| 4 | dose_cos | 8.8438/8.8024/8.8346 |
| 8 | baseline | 9.4430/9.4359/9.4095 |
| 8 | dose_const | 8.7506/8.7404/8.7389 |
| 8 | dose_cos | 8.7428/8.7375/8.7426 |
| 16 | baseline | 10.8706/10.9913/10.9023 |
| 16 | dose_const | 8.7629/8.7851/8.7535 |
| 16 | dose_cos | 8.7173/8.7480/8.7383 |


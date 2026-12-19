# P0b analysis (read-only)

- experiment=20261219-online-collapse date=2026-12-19 env={'python': '3.14.7', 'torch': '2.13.0+cpu', 'threads': 16, 'device': 'cpu'}
- data: chars=100175 vocab=2472 sha256=dd0f23a88e2cae21... split_seed=20261218
- split chars: train=72529 val=15176 test=12465; chunks: train=1133 val=237 test=194; T=12416; uniform_bpc=11.2715
- lr0=0.003 (fixed; no tuning in P0b), clip=1.0, replay_cap=64
- wall_sec_total=2665.1
- P0 n-gram reference: online 6.7531 bpc @ 6,373,800 FLOPs; frozen 7.0739 bpc @ 5,937,700 FLOPs

## Accounting checks
- cells checked: 24; formula/mean errors: 0
- FLOPs: baseline/decay/replay = 6*N*T*M; clip adds 4*N*test_chunks*M (global-norm/scale approx, +1.04%).

## Replication gate (baseline vs P0 mean, tolerance 0.005 bpc)

| scale | M | P0 mean | baseline mean | diff | pass |
|---|---:|---:|---:|---:|---|
| medium | 4 | 8.8855 | 8.8855 | +0.00000 | PASS |
| medium | 8 | 8.9656 | 8.9656 | +0.00000 | PASS |
| medium | 16 | 9.9198 | 9.9198 | +0.00000 | PASS |
| large | 4 | 8.7993 | 8.7993 | +0.00000 | PASS |
| large | 8 | 9.4295 | 9.4295 | +0.00000 | PASS |
| large | 16 | 10.9214 | 10.9214 | +0.00000 | PASS |

Replication gate: PASS

## Test bpc by scale, arm, budget (mean±population std over 3 seeds)

| scale | M | baseline | clip | decay | replay |
|---|---:|---:|---:|---:|---:|
| medium | 4 | 8.8855±0.0114 | 8.8828±0.0093 | 8.9864±0.0103 | 9.0389±0.0100 |
| medium | 8 | 8.9656±0.0120 | 8.9840±0.0168 | 8.8399±0.0117 | 9.2955±0.0211 |
| medium | 16 | 9.9198±0.0193 | 9.8749±0.0280 | 9.4961±0.0352 | 10.1644±0.0158 |
| large | 4 | 8.7993±0.0165 | 8.8131±0.0207 | 8.8270±0.0177 | 9.0270±0.0083 |
| large | 8 | 9.4295±0.0144 | 9.3294±0.0181 | 9.0352±0.0073 | 9.5625±0.0336 |
| large | 16 | 10.9214±0.0511 | 10.8401±0.0426 | 10.1456±0.0263 | 10.3867±0.0127 |

## Mean total FLOPs (G = 1e9)

| scale | M | baseline | clip | decay | replay |
|---|---:|---:|---:|---:|---:|
| medium | 4 | 70.71 | 71.44 | 70.71 | 70.71 |
| medium | 8 | 141.42 | 142.89 | 141.42 | 141.42 |
| medium | 16 | 282.83 | 285.78 | 282.83 | 282.83 |
| large | 4 | 137.13 | 138.56 | 137.13 | 137.13 |
| large | 8 | 274.26 | 277.12 | 274.26 | 274.26 |
| large | 16 | 548.53 | 554.24 | 548.53 | 548.53 |

## Pre-registered recovery criteria (M=16 primary; fixed lr0)
- Delta16 = baseline(M=16) mean - rule(M=16) mean; positive = rule better. Recovery: Delta16 >= 0.2, 3/3 paired seeds improved, and rule M16 <= rule M4.

| scale | rule | baseline M16 | rule M16 | Delta16 | seeds better | rule M4 | rule M16 <= rule M4 | status |
|---|---|---:|---:|---:|---:|---:|---|---|
| medium | clip | 9.9198 | 9.8749 | +0.0448 | 3/3 | 8.8828 | no | **no-support** |
| medium | decay | 9.9198 | 9.4961 | +0.4236 | 3/3 | 8.9864 | no | **positive-not-recovered** |
| medium | replay | 9.9198 | 10.1644 | -0.2446 | 0/3 | 9.0389 | no | **no-support** |
| large | clip | 10.9214 | 10.8401 | +0.0813 | 3/3 | 8.8131 | no | **no-support** |
| large | decay | 10.9214 | 10.1456 | +0.7758 | 3/3 | 8.8270 | no | **positive-not-recovered** |
| large | replay | 10.9214 | 10.3867 | +0.5347 | 3/3 | 9.0270 | no | **positive-not-recovered** |

- clip: two-scale recovery=no; any-scale recovery=no; medium=no-support, large=no-support
- decay: two-scale recovery=no; any-scale recovery=no; medium=positive-not-recovered, large=positive-not-recovered
- replay: two-scale recovery=no; any-scale recovery=no; medium=no-support, large=positive-not-recovered

## Secondary: paired improvements vs baseline at M=8 and M=16

| scale | rule | Delta8 | seeds better M8 | Delta16 | seeds better M16 |
|---|---|---:|---:|---:|---:|
| medium | clip | -0.0184 | 0/3 | +0.0448 | 3/3 |
| medium | decay | +0.1257 | 3/3 | +0.4236 | 3/3 |
| medium | replay | -0.3298 | 0/3 | -0.2446 | 0/3 |
| large | clip | +0.1000 | 3/3 | +0.0813 | 3/3 |
| large | decay | +0.3943 | 3/3 | +0.7758 | 3/3 |
| large | replay | -0.1330 | 0/3 | +0.5347 | 3/3 |

## Clip diagnostic stats (pre-clip gradient norm)

| scale | M | mean of per-run mean norm | max norm | clipped step frac (mean) |
|---|---:|---:|---:|---:|
| medium | 4 | 0.8892 | 4.3701 | 0.1370 |
| medium | 8 | 1.1548 | 5.4156 | 0.6710 |
| medium | 16 | 2.3139 | 34.7109 | 0.8306 |
| large | 4 | 1.1853 | 5.6425 | 0.8308 |
| large | 8 | 1.9964 | 10.1933 | 0.9519 |
| large | 16 | 4.0565 | 46.7874 | 0.9056 |

## Reference comparison (P0 Offline anchors and n-gram)

- medium M=4: best P0b mean = 8.8828 (clip) @ 71.44G; P0 Offline anchor = 9.1708 @ 78.79G; P0 Pure online = 8.8855; gap to n-gram online 6.7531 = +2.1297 bpc; FLOPs ratio vs n-gram online = 11209x
- medium M=8: best P0b mean = 8.8399 (decay) @ 141.42G; P0 Offline anchor = 8.9501 @ 149.95G; P0 Pure online = 8.9656; gap to n-gram online 6.7531 = +2.0868 bpc; FLOPs ratio vs n-gram online = 22187x
- medium M=16: best P0b mean = 9.4961 (decay) @ 282.83G; P0 Offline anchor = 8.4601 @ 291.09G; P0 Pure online = 9.9198; gap to n-gram online 6.7531 = +2.7430 bpc; FLOPs ratio vs n-gram online = 44374x
- large M=4: best P0b mean = 8.7993 (baseline) @ 137.13G; P0 Offline anchor = 9.0455 @ 152.80G; P0 Pure online = 8.7993; gap to n-gram online 6.7531 = +2.0461 bpc; FLOPs ratio vs n-gram online = 21515x
- large M=8: best P0b mean = 9.0352 (decay) @ 274.26G; P0 Offline anchor = 8.6048 @ 290.82G; P0 Pure online = 9.4295; gap to n-gram online 6.7531 = +2.2820 bpc; FLOPs ratio vs n-gram online = 43030x
- large M=16: best P0b mean = 10.1456 (decay) @ 548.53G; P0 Offline anchor = 7.9399 @ 564.55G; P0 Pure online = 10.9214; gap to n-gram online 6.7531 = +3.3925 bpc; FLOPs ratio vs n-gram online = 86060x

- Overall best P0b mean: 8.7993 bpc (baseline, large M=4) @ 137.13G; n-gram online 6.7531 @ 6,373,800; any P0b condition <= n-gram online? no.
- Largest tested P0b total FLOPs = 554,242,790,400

## Per-seed appendix (seed 0/1/2 test bpc)

**medium**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8871/8.8986/8.8709 |
| 4 | clip | 8.8916/8.8870/8.8699 |
| 4 | decay | 8.9854/8.9995/8.9744 |
| 4 | replay | 9.0259/9.0504/9.0405 |
| 8 | baseline | 8.9489/8.9765/8.9714 |
| 8 | clip | 8.9641/8.9829/9.0051 |
| 8 | decay | 8.8506/8.8455/8.8236 |
| 8 | replay | 9.2706/9.2937/9.3221 |
| 16 | baseline | 9.8971/9.9178/9.9443 |
| 16 | clip | 9.8571/9.8531/9.9145 |
| 16 | decay | 9.4477/9.5107/9.5301 |
| 16 | replay | 10.1698/10.1429/10.1804 |

**large**

| M | arm | seed0 / seed1 / seed2 |
|---:|---|---|
| 4 | baseline | 8.8133/8.7760/8.8086 |
| 4 | clip | 8.8164/8.7862/8.8367 |
| 4 | decay | 8.8438/8.8024/8.8346 |
| 4 | replay | 9.0185/9.0383/9.0243 |
| 8 | baseline | 9.4430/9.4359/9.4095 |
| 8 | clip | 9.3534/9.3252/9.3097 |
| 8 | decay | 9.0437/9.0259/9.0359 |
| 8 | replay | 9.5166/9.5748/9.5959 |
| 16 | baseline | 10.8706/10.9913/10.9023 |
| 16 | clip | 10.7838/10.8499/10.8867 |
| 16 | decay | 10.1129/10.1772/10.1468 |
| 16 | replay | 10.3692/10.3923/10.3987 |


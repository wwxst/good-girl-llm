# P0 analysis (read-only)

- data chars=100175 vocab=2472 sha256=dd0f23a88e2cae21… split_seed=20261218
- same-dist split chars: train=72529 val=15176 test=12465; chunked: train=72512 val=15168 test=12416
- uniform bpc=11.2715; ngram selected alpha=32.0 eta=0.05 (val bpc=6.8631)
- n-gram same-dist: online test=6.7531 bpc, FLOPs=6,373,800; frozen test=7.0739 bpc, FLOPs=5,937,700

## Accounting checks
- formula/seed checks: OK
- note: Offline total FLOPs includes frozen test forward (2N·T); Offline+Online total does not add a separate frozen forward; Ratio columns show actual totals.

## Pre-registered sanity check (Offline at M=16)

| scale | offline test mean | seed0 test | val (seed0, selected lr) | mean-val | seed0-val | < uniform? | <=1.0? |
|---|---:|---:|---:|---:|---:|---|---|
| small | 8.9837 | 8.9802 | 9.0317 | -0.0480 | -0.0515 | yes | yes |
| medium | 8.4601 | 8.3549 | 8.4468 | +0.0132 | -0.0919 | yes | yes |
| large | 7.9399 | 7.9061 | 8.0083 | -0.0684 | -0.1022 | yes | yes |

Sanity global pass (criterion uses mean test vs seed0 val): PASS
Note: val is selected on seed 0 only; seed0-val is the like-for-like comparison, mean-val is the pre-registered check as written.

## Same-distribution results (mean over 3 seeds unless stated)

### scale=small params=104,376

| M | target chars | Offline bpc (val) | Off+Online bpc | PureOnline bpc | d on-off | off>on seeds | d (off+on)-off | off+on>off seeds | Offline FLOPs | Off+On FLOPs | Online FLOPs | actual train chars (off/off+on) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 12416 | 11.0833 (11.1200) | n/a | 9.2946 | +1.7887 | 3/3 | n/a | n/a | 11.57G | n/a | 7.78G | 14336-14336 / n/a |
| 2 | 24832 | 10.6993 (10.8070) | 9.4207 | 9.1614 | +1.5379 | 3/3 | +1.2786 | 3/3 | 19.27G | 16.75G | 15.55G | 26624-26624 / 14336-14336 |
| 4 | 49664 | 9.4533 (9.5559) | 9.2719 | 9.1308 | +0.3224 | 3/3 | +0.1813 | 3/3 | 34.66G | 32.14G | 31.10G | 51200-51200 / 38912-38912 |
| 8 | 99328 | 9.1073 (9.1585) | 9.0786 | 8.9167 | +0.1906 | 3/3 | +0.0286 | 3/3 | 65.96G | 63.45G | 62.20G | 101184-101184 / 88896-88896 |
| 16 | 198656 | 8.9837 (9.0317) | 8.9984 | 9.1597 | -0.1760 | 0/3 | -0.0147 | 1/3 | 128.04G | 125.53G | 124.41G | 200320-200320 / 188032-188032 |

### scale=medium params=237,288

| M | target chars | Offline bpc (val) | Off+Online bpc | PureOnline bpc | d on-off | off>on seeds | d (off+on)-off | off+on>off seeds | Offline FLOPs | Off+On FLOPs | Online FLOPs | actual train chars (off/off+on) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 12416 | 10.6203 (10.7202) | n/a | 9.1790 | +1.4413 | 3/3 | n/a | n/a | 26.30G | n/a | 17.68G | 14336-14336 / n/a |
| 2 | 24832 | 9.3533 (9.4050) | 9.1983 | 9.0022 | +0.3511 | 3/3 | +0.1550 | 3/3 | 43.80G | 38.09G | 35.35G | 26624-26624 / 14336-14336 |
| 4 | 49664 | 9.1708 (9.2387) | 8.9073 | 8.8855 | +0.2852 | 3/3 | +0.2634 | 3/3 | 78.79G | 73.08G | 70.71G | 51200-51200 / 38912-38912 |
| 8 | 99328 | 8.9501 (8.9650) | 8.8840 | 8.9656 | -0.0155 | 2/3 | +0.0662 | 3/3 | 149.95G | 144.24G | 141.42G | 101184-101184 / 88896-88896 |
| 16 | 198656 | 8.4601 (8.4468) | 8.5867 | 9.9198 | -1.4597 | 0/3 | -0.1267 | 0/3 | 291.09G | 285.38G | 282.83G | 200320-200320 / 188032-188032 |

### scale=large params=460,200

| M | target chars | Offline bpc (val) | Off+Online bpc | PureOnline bpc | d on-off | off>on seeds | d (off+on)-off | off+on>off seeds | Offline FLOPs | Off+On FLOPs | Online FLOPs | actual train chars (off/off+on) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 12416 | 9.4775 (9.5118) | n/a | 9.0672 | +0.4103 | 3/3 | n/a | n/a | 51.01G | n/a | 34.28G | 14336-14336 / n/a |
| 2 | 24832 | 9.2939 (9.3476) | 8.9422 | 9.0104 | +0.2836 | 3/3 | +0.3518 | 3/3 | 84.94G | 73.87G | 68.57G | 26624-26624 / 14336-14336 |
| 4 | 49664 | 9.0455 (9.1254) | 8.8347 | 8.7993 | +0.2462 | 3/3 | +0.2108 | 3/3 | 152.80G | 141.73G | 137.13G | 51200-51200 / 38912-38912 |
| 8 | 99328 | 8.6048 (8.6754) | 8.6634 | 9.4295 | -0.8246 | 0/3 | -0.0586 | 0/3 | 290.82G | 279.74G | 274.26G | 101184-101184 / 88896-88896 |
| 16 | 198656 | 7.9399 (8.0083) | 8.0816 | 10.9214 | -2.9815 | 0/3 | -0.1417 | 0/3 | 564.55G | 553.48G | 548.53G | 200320-200320 / 188032-188032 |

## Pre-registered criterion checks

### Pure online vs matched-budget Offline (criterion: improvement >= 0.2 bpc, >=2/3 seeds same direction, >=2 budgets)

| scale | M | offline bpc | online bpc | improvement (off-on) | seeds online<off | pass cell |
|---|---:|---:|---:|---:|---:|---|
| small | 1 | 11.0833 | 9.2946 | +1.7887 | 3/3 | PASS |
| small | 2 | 10.6993 | 9.1614 | +1.5379 | 3/3 | PASS |
| small | 4 | 9.4533 | 9.1308 | +0.3224 | 3/3 | PASS |
| small | 8 | 9.1073 | 8.9167 | +0.1906 | 3/3 | no |
| small | 16 | 8.9837 | 9.1597 | -0.1760 | 0/3 | no |
| **small subtotal** | | | | | | 3/5 cells |
| medium | 1 | 10.6203 | 9.1790 | +1.4413 | 3/3 | PASS |
| medium | 2 | 9.3533 | 9.0022 | +0.3511 | 3/3 | PASS |
| medium | 4 | 9.1708 | 8.8855 | +0.2852 | 3/3 | PASS |
| medium | 8 | 8.9501 | 8.9656 | -0.0155 | 2/3 | no |
| medium | 16 | 8.4601 | 9.9198 | -1.4597 | 0/3 | no |
| **medium subtotal** | | | | | | 3/5 cells |
| large | 1 | 9.4775 | 9.0672 | +0.4103 | 3/3 | PASS |
| large | 2 | 9.2939 | 9.0104 | +0.2836 | 3/3 | PASS |
| large | 4 | 9.0455 | 8.7993 | +0.2462 | 3/3 | PASS |
| large | 8 | 8.6048 | 9.4295 | -0.8246 | 0/3 | no |
| large | 16 | 7.9399 | 10.9214 | -2.9815 | 0/3 | no |
| **large subtotal** | | | | | | 3/5 cells |

Total passing cells: 9/15 (criterion wording does not specify scale; report per-scale and total counts above).

### Offline+Online vs matched-budget Offline (criterion: improvement >= 0.1 bpc, 3/3 seeds same direction, >=2 budgets)

| scale | M | offline bpc | off+on bpc | improvement (off - off+on) | seeds off+on<off | pass cell |
|---|---:|---:|---:|---:|---:|---|
| small | 2 | 10.6993 | 9.4207 | +1.2786 | 3/3 | PASS |
| small | 4 | 9.4533 | 9.2719 | +0.1813 | 3/3 | PASS |
| small | 8 | 9.1073 | 9.0786 | +0.0286 | 3/3 | no |
| small | 16 | 8.9837 | 8.9984 | -0.0147 | 1/3 | no |
| **small subtotal** | | | | | | 2/4 cells |
| medium | 2 | 9.3533 | 9.1983 | +0.1550 | 3/3 | PASS |
| medium | 4 | 9.1708 | 8.9073 | +0.2634 | 3/3 | PASS |
| medium | 8 | 8.9501 | 8.8840 | +0.0662 | 3/3 | no |
| medium | 16 | 8.4601 | 8.5867 | -0.1267 | 0/3 | no |
| **medium subtotal** | | | | | | 2/4 cells |
| large | 2 | 9.2939 | 8.9422 | +0.3518 | 3/3 | PASS |
| large | 4 | 9.0455 | 8.8347 | +0.2108 | 3/3 | PASS |
| large | 8 | 8.6048 | 8.6634 | -0.0586 | 0/3 | no |
| large | 16 | 7.9399 | 8.0816 | -0.1417 | 0/3 | no |
| **large subtotal** | | | | | | 2/4 cells |

Total passing cells: 6/12.

### Relative to n-gram strong baseline

- n-gram online: 6.7531 bpc at total FLOPs 6,373,800 (75.0 FLOPs/char over train+test)
- n-gram frozen: 7.0739 bpc at total FLOPs 5,937,700

| scale | M | Offline bpc / FLOPs (ratio vs n-gram online) | Off+On bpc / FLOPs (ratio) | Online bpc / FLOPs (ratio) | any neural <= ngram? |
|---|---:|---|---|---|---|
| small | 1 | 11.0833 / 11.57G (1815x) | n/a | 9.2946 / 7.78G (1220x) | no |
| small | 2 | 10.6993 / 19.27G (3023x) | 9.4207 / 16.75G (2629x) | 9.1614 / 15.55G (2440x) | no |
| small | 4 | 9.4533 / 34.66G (5437x) | 9.2719 / 32.14G (5043x) | 9.1308 / 31.10G (4880x) | no |
| small | 8 | 9.1073 / 65.96G (10348x) | 9.0786 / 63.45G (9954x) | 8.9167 / 62.20G (9759x) | no |
| small | 16 | 8.9837 / 128.04G (20089x) | 8.9984 / 125.53G (19695x) | 9.1597 / 124.41G (19519x) | no |
| medium | 1 | 10.6203 / 26.30G (4127x) | n/a | 9.1790 / 17.68G (2773x) | no |
| medium | 2 | 9.3533 / 43.80G (6872x) | 9.1983 / 38.09G (5976x) | 9.0022 / 35.35G (5547x) | no |
| medium | 4 | 9.1708 / 78.79G (12361x) | 8.9073 / 73.08G (11465x) | 8.8855 / 70.71G (11094x) | no |
| medium | 8 | 8.9501 / 149.95G (23526x) | 8.8840 / 144.24G (22630x) | 8.9656 / 141.42G (22187x) | no |
| medium | 16 | 8.4601 / 291.09G (45670x) | 8.5867 / 285.38G (44774x) | 9.9198 / 282.83G (44374x) | no |
| large | 1 | 9.4775 / 51.01G (8003x) | n/a | 9.0672 / 34.28G (5379x) | no |
| large | 2 | 9.2939 / 84.94G (13327x) | 8.9422 / 73.87G (11589x) | 9.0104 / 68.57G (10757x) | no |
| large | 4 | 9.0455 / 152.80G (23973x) | 8.8347 / 141.73G (22236x) | 8.7993 / 137.13G (21515x) | no |
| large | 8 | 8.6048 / 290.82G (45627x) | 8.6634 / 279.74G (43889x) | 9.4295 / 274.26G (43030x) | no |
| large | 16 | 7.9399 / 564.55G (88574x) | 8.0816 / 553.48G (86836x) | 10.9214 / 548.53G (86060x) | no |

- neural condition cells checked: 42 (15 Offline + 12 Off+On + 15 PureOnline).
No neural condition cell in tested budgets beats n-gram online bpc; closest neural cell is +1.1868 bpc above n-gram online (positive = worse than n-gram; large Offline M=16).
Largest tested pure-online total FLOPs = 548,528,947,200.0 = 86060x n-gram online.
Largest tested neural total FLOPs = 564,551,270,400.0 (large Offline M=16) = 88574x n-gram online; crossover multiplier is > that (not reached).

## Topic-shift stress split (secondary; medium scale reused hyperparameters)

- chars: train=80140 test=20035; chunks: train=1252 test=313; test_chars T_s=20032
- n-gram (same-dist selected): online test=7.2930, frozen test=8.2697

| M | Offline bpc (val sel lr) | Off+On bpc | Online bpc | d off-(off+on) | seeds off+on<off | d off-online | seeds online<off | Offline FLOPs | Off+On FLOPs | Online FLOPs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9.6672 | 8.7173 | 8.6574 | +0.9500 | 3/3 | +1.0098 | 3/3 | 67.82G | 57.68G | 57.04G |
| 4 | 9.5012 | 8.5781 | 8.4007 | +0.9231 | 3/3 | +1.1005 | 3/3 | 123.59G | 115.99G | 114.08G |
| 8 | 9.1911 | 8.4783 | 8.7103 | +0.7128 | 3/3 | +0.4808 | 3/3 | 237.67G | 230.07G | 228.16G |
| 16 | 8.7810 | 8.3697 | 9.6652 | +0.4112 | 3/3 | -0.8843 | 0/3 | 465.83G | 458.24G | 456.32G |

### Topic-shift criterion check (Off+On improves >=0.2 bpc and 3/3 seeds, any M?)
- Passing M values on topic shift: [(2, 0.9499833333333338, 3), (4, 0.9230599999999995, 3), (8, 0.7128499999999995, 3), (16, 0.4112433333333332, 3)]

## Per-seed test bpc appendix (same-distribution)

### small

| M | Offline seeds 0/1/2 | Off+On seeds 0/1/2 | PureOnline seeds 0/1/2 |
|---:|---|---|---|
| 1 | 11.1171/11.0526/11.0801 | n/a | 9.3002/9.3010/9.2825 |
| 2 | 10.7998/10.5910/10.7072 | 9.3863/9.4548/9.4211 | 9.1741/9.1731/9.1370 |
| 4 | 9.5262/9.3758/9.4578 | 9.2585/9.2825/9.2748 | 9.1090/9.1565/9.1270 |
| 8 | 9.1127/9.0872/9.1220 | 9.0831/9.0641/9.0887 | 8.9145/8.9308/8.9049 |
| 16 | 8.9802/8.9834/8.9876 | 9.0246/8.9779/8.9926 | 9.1378/9.1509/9.1902 |

### medium

| M | Offline seeds 0/1/2 | Off+On seeds 0/1/2 | PureOnline seeds 0/1/2 |
|---:|---|---|---|
| 1 | 10.7065/10.4783/10.6761 | n/a | 9.1812/9.1775/9.1782 |
| 2 | 9.3809/9.3275/9.3515 | 9.1566/9.2884/9.1500 | 8.9958/9.0094/9.0013 |
| 4 | 9.1656/9.1839/9.1627 | 8.9080/8.9328/8.8812 | 8.8871/8.8986/8.8709 |
| 8 | 8.8957/8.9810/8.9737 | 8.8808/8.9167/8.8544 | 8.9489/8.9765/8.9714 |
| 16 | 8.3549/8.5268/8.4985 | 8.5008/8.6537/8.6057 | 9.8971/9.9178/9.9443 |

### large

| M | Offline seeds 0/1/2 | Off+On seeds 0/1/2 | PureOnline seeds 0/1/2 |
|---:|---|---|---|
| 1 | 9.4660/9.5026/9.4639 | n/a | 9.0948/9.0461/9.0607 |
| 2 | 9.2800/9.3371/9.2647 | 8.9570/8.9099/8.9596 | 9.0205/8.9866/9.0239 |
| 4 | 9.0387/9.0649/9.0329 | 8.8185/8.8180/8.8675 | 8.8133/8.7760/8.8086 |
| 8 | 8.5623/8.6248/8.6274 | 8.6327/8.6923/8.6653 | 9.4430/9.4359/9.4095 |
| 16 | 7.9061/7.9592/7.9544 | 8.0485/8.0946/8.1016 | 10.8706/10.9913/10.9023 |

## Run metadata

- wall_sec_total=4459.9
- env={'python': '3.14.7', 'torch': '2.13.0+cpu', 'threads': 16, 'device': 'cpu'}
- offline LR grid=[0.001, 0.002, 0.004]; adapt=[0.001, 0.003, 0.01]; online=[0.003, 0.01, 0.03]

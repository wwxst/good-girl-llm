# Sparse parity probe

Exploratory synthetic prequential test, not P0d. Protocol in source comments. No tuning. 20 seeds per condition, 256 observations each, known 10% label noise for Bayesian arms. Exact-context KT is a memorization baseline; full parity Bayesian mixture is the stronger structural baseline. Loss is predictive mixture likelihood before posterior normalization (joint update algebra). Candidate updates are not FLOPs; KT uses one count update per sample. Timing is combined, not per arm. Seeds 1–20 are poorly dispersed under first LCG draw, so true masks may repeat; inspect raw data. No independent validation set needed for fixed settings, but no external test. Sparse prior encodes the stationary generator family; not autonomous discovery of representation. Drift is deliberately outside sparse family; neither Bayesian arm has forgetting. No claim about language or general intelligence.

Results:
```json
[
  {
    "drift": false,
    "kt": 0.8817691119236197,
    "sparse": 0.4862493909145476,
    "full": 0.49714996370505926,
    "sparseUpdates": 9472,
    "fullUpdates": 65536,
    "ms": 14.7
  },
  {
    "drift": true,
    "kt": 0.9734947682021369,
    "sparse": 1.1245682730409214,
    "full": 1.0942042734015247,
    "sparseUpdates": 9472,
    "fullUpdates": 65536,
    "ms": 14.5
  }
]
```

Reproduce: node experiment.js. Source executed as equivalent inline JS in V8; archived file not independently rerun. No repository-wide audit or state updates.
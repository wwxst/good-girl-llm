# -*- coding: utf-8 -*-
"""
在线学习探针 P1（对应 research/AUTONOMOUS_LLM_PROGRAM.md 的 H2 / P1）

问题：不依赖反向传播、没有独立训练阶段的在线预测器，在字符级中文语料上
      “每字符 FLOPs–压缩率（bpc）”能到哪一步？和“训练完冻结”的离线做法差多少？

模型（已知思想的极简实现，不声称原创）：
  - 阶数 1..K 的字符 n-gram 插值回退：
        P_k(c) = (count_k(ctx, c) + alpha * P_{k-1}(c)) / (total_k(ctx) + alpha)
    其中 P_0 为均匀分布 1/V。
  - 在线混合：P_mix(c) = sum_k w_k * P_k(c)，权重 w 用 Hedge（指数梯度）在线更新，
    不需要反向传播；每字符只做 O(K) 次算术。
  - 评估指标：交叉熵 bits/char（bpc，越低越好）。

数据：model-lab/examples/foundation/pretraining.txt（约 10 万字符中文材料）
     前 80% 为流式学习段，后 20% 为评估段。
     在线模式：评估段仍持续更新（边预测边学习，无独立训练阶段）。
     冻结模式：评估段不更新（等价于“离线训练完冻结”）。
     alpha / eta 只在学习段（前 80%）上选，评估段不参与选参。

运行：py -3.14 experiment.py > raw.json
"""
import hashlib
import json
import math
import pathlib
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # 仓库根目录
DATA = ROOT / "model-lab" / "examples" / "foundation" / "pretraining.txt"

ORDERS = (1, 2, 3, 4, 5)   # 用到的上下文阶数
SPLIT_RATIO = 0.8
ALPHA_GRID = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
ETA_GRID = (0.02, 0.05, 0.1, 0.2)


class OnlineNgramMixer:
    """阶数 1..K 的插值 n-gram + Hedge 在线混合。"""

    def __init__(self, orders, vocab_size, alpha=1.0, eta=0.05):
        self.orders = list(orders)
        self.V = vocab_size
        self.alpha = alpha
        self.eta = eta
        self.K = len(self.orders)
        self.tables = [dict() for _ in self.orders]  # 每阶: ctx字符串 -> {字符: 次数}
        self.totals = [dict() for _ in self.orders]  # 每阶: ctx字符串 -> 总次数
        self.logw = [0.0] * self.K                   # 混合权重（对数域，初始均匀）

    def weights(self):
        m = max(self.logw)
        ex = [math.exp(x - m) for x in self.logw]
        s = sum(ex)
        return [x / s for x in ex]

    def step(self, text, t, update=True):
        """处理位置 t 的字符，返回 (各阶概率 ps, 混合概率 p_mix)。"""
        c = text[t]
        p = 1.0 / self.V  # P_0 均匀
        ps = []
        ctxs = []
        for i, k in enumerate(self.orders):
            ctx = text[t - k:t] if k <= t else None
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
        p_mix = 0.0
        for wi, pi in zip(w, ps):
            p_mix += wi * pi
        if update:
            # 1) 混合权重在线更新：对 log 损失做指数梯度（Hedge）
            for i in range(self.K):
                self.logw[i] += self.eta * (ps[i] / p_mix)
            m = max(self.logw)
            for i in range(self.K):
                self.logw[i] -= m
            # 2) 计数表更新（这就是“学习”）
            for i, k in enumerate(self.orders):
                ctx = ctxs[i]
                if ctx is not None:
                    d = self.tables[i].get(ctx)
                    if d is None:
                        d = {}
                        self.tables[i][ctx] = d
                        self.totals[i][ctx] = 0
                    d[c] = d.get(c, 0) + 1
                    self.totals[i][ctx] += 1
        return ps, p_mix


def run_stream(text, split, alpha, eta, update_eval=True, chunk=None):
    """跑完整条文本流。

    update_eval=True  -> 在线模式：评估段继续更新（边预测边学习）
    update_eval=False -> 冻结模式：评估段不更新（离线训练后冻结）
    返回学习段/评估段 bpc 与各阶单模型 bpc、以及评估段分块 bpc。
    """
    vocab = len(set(text))
    model = OnlineNgramMixer(ORDERS, vocab, alpha=alpha, eta=eta)
    n = len(text)
    K = len(ORDERS)
    start = K  # 前 K 个位置没有完整上下文，不计入统计
    train_bits = train_n = 0.0
    eval_bits = eval_n = 0.0
    eval_bits_k = [0.0] * K
    chunk_bits = {}
    chunk_n = {}
    for t in range(start, n):
        do_update = (t < split) or update_eval
        ps, p_mix = model.step(text, t, update=do_update)
        bits = -math.log2(p_mix)
        if t < split:
            train_bits += bits
            train_n += 1
        else:
            eval_bits += bits
            eval_n += 1
            for i in range(K):
                eval_bits_k[i] += -math.log2(ps[i])
            if chunk:
                ci = (t - split) // chunk
                chunk_bits[ci] = chunk_bits.get(ci, 0.0) + bits
                chunk_n[ci] = chunk_n.get(ci, 0) + 1
    out = {
        "train_bpc": train_bits / train_n,
        "eval_bpc": eval_bits / eval_n,
        "eval_bpc_by_order": {str(ORDERS[i]): eval_bits_k[i] / eval_n for i in range(K)},
    }
    if chunk:
        out["eval_bpc_chunks"] = {
            str(ci): chunk_bits[ci] / chunk_n[ci] for ci in sorted(chunk_bits)
        }
    return out


def main():
    raw = DATA.read_bytes()
    text = raw.decode("utf-8")
    sha = hashlib.sha256(raw).hexdigest()
    vocab = len(set(text))
    split = int(len(text) * SPLIT_RATIO)
    K = len(ORDERS)

    # 1) 学习段上选 alpha / eta（评估段不参与）
    sweep = []
    best = None
    for alpha in ALPHA_GRID:
        for eta in ETA_GRID:
            t0 = time.perf_counter()
            r = run_stream(text, split, alpha, eta, update_eval=True)
            dt = time.perf_counter() - t0
            sweep.append({"alpha": alpha, "eta": eta, "train_bpc": round(r["train_bpc"], 4),
                          "eval_bpc": round(r["eval_bpc"], 4), "sec": round(dt, 2)})
            if best is None or r["train_bpc"] < best[0]:
                best = (r["train_bpc"], alpha, eta)
    _, best_alpha, best_eta = best

    # 2) 正式运行：在线 vs 冻结，并记录评估段分块曲线
    chunk = max(1, (len(text) - split) // 5)
    t0 = time.perf_counter()
    online = run_stream(text, split, best_alpha, best_eta, update_eval=True, chunk=chunk)
    sec_online = time.perf_counter() - t0
    t0 = time.perf_counter()
    frozen = run_stream(text, split, best_alpha, best_eta, update_eval=False)
    sec_frozen = time.perf_counter() - t0

    # 3) FLOPs/char 解析估计（不含哈希查表；每字符 O(K) 次算术）
    flops_per_char = (
        4 * K        # 插值回退：(cnt + alpha*p)/(tot + alpha)
        + 2 * K      # 混合 p_mix = sum w_k p_k
        + 3 * K      # 权重更新 logw += eta * p_k / p_mix
        + 4 * K      # exp 与归一化
        + 10         # log2 与累计
    )

    # 4) 通用压缩器参照（整文件 bpc，只作量级参照，不与评估段严格可比）
    import bz2, lzma, zlib
    comp = {
        "zlib": round(len(zlib.compress(raw, 9)) * 8 / len(text), 4),
        "bz2": round(len(bz2.compress(raw, 9)) * 8 / len(text), 4),
        "lzma": round(len(lzma.compress(raw, preset=9)) * 8 / len(text), 4),
    }

    result = {
        "probe": "P1-online-ngram-mixer",
        "date": "2026-12-18",
        "data": {
            "path": "model-lab/examples/foundation/pretraining.txt",
            "bytes": len(raw), "chars": len(text), "vocab": vocab,
            "sha256": sha, "split_char": split,
            "bytes_per_char": round(len(raw) / len(text), 3),
        },
        "config": {"orders": list(ORDERS), "alpha": best_alpha, "eta": best_eta,
                   "selection": "alpha/eta chosen on first 80% train_bpc only"},
        "sweep_train_slice": sweep,
        "online": online,
        "frozen_eval": {"eval_bpc": frozen["eval_bpc"],
                        "eval_bpc_by_order": frozen["eval_bpc_by_order"]},
        "uniform_baseline_bpc": round(math.log2(vocab), 4),
        "flops_per_char_est": flops_per_char,
        "compressor_baselines_bpc_whole_file": comp,
        "wall_sec_online": round(sec_online, 2),
        "wall_sec_frozen": round(sec_frozen, 2),
        "chars_per_sec_online": int(len(text) / sec_online),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

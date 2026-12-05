#!/usr/bin/env python3
# DEV-03B5b-4B: 无阶段标签的任务返回与局部补丁记忆
# 仅使用 Python 标准库、NumPy、PyTorch。测试标签只用于离线评估，不传给智能体。

import argparse, csv, gzip, json, math, os, random, time, platform, shutil
from collections import defaultdict, deque
import numpy as np
import torch
from torch import nn

STATES = 16
ACTIONS = 4
NOISE = 0.20
MODEL_NOISE = max(NOISE, 0.01)
EPSILON = 0.30
INITIAL_STEPS = 512
PHASE_STEPS = 384
WINDOW = 24
MIN_EVIDENCE = 16
LOG_BF_THRESHOLD = math.log(20.0)
METHODS = ["cumulative_table", "sliding_table", "episodic_patch", "mlp"]
PHASES = ["A_initial", "B_new", "C_local", "A_return"]

def log_likelihood(observations, candidate_action):
    # 每条记录为(action, reward)。噪声率已知；智能体不知道正确行动。
    if not observations:
        return 0.0
    good = math.log(1.0 - MODEL_NOISE)
    bad = math.log(MODEL_NOISE)
    score = 0.0
    for action, reward in observations:
        predicted_success = (action == candidate_action)
        score += good if (bool(reward) == predicted_success) else bad
    return score

class TableAgent:
    def __init__(self, mode, seed):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.all_obs = [[] for _ in range(STATES)]
        self.recent = [deque(maxlen=WINDOW) for _ in range(STATES)]
        self.archive = []
        self.latest_mapping = np.zeros(STATES, dtype=np.int64)
        self.patch_count = 0
        self.comparisons = 0

    def _map_from(self, s, obs):
        if not obs:
            return int(self.rng.integers(ACTIONS))
        scores = [log_likelihood(obs, a) for a in range(ACTIONS)]
        best = max(scores)
        ties = [a for a, v in enumerate(scores) if abs(v-best) < 1e-9]
        return int(self.rng.choice(ties))

    def predict(self, s):
        if self.mode == "cumulative_table":
            obs = self.all_obs[s]
            return self._map_from(s, obs)
        if self.mode == "sliding_table":
            return self._map_from(s, list(self.recent[s]))
        # Episodic patch memory: per-state retrieval over stored mapping snapshots.
        if not self.archive:
            return self._map_from(s, self.all_obs[s])
        obs = list(self.recent[s])
        if len(obs) < 4:
            return int(self.latest_mapping[s])
        candidates = sorted(set(int(m[s]) for m in self.archive))
        self.comparisons += len(candidates)
        scores = {a: log_likelihood(obs, a) for a in candidates}
        best = max(scores.values())
        ties = [a for a, v in scores.items() if abs(v-best) < 1e-9]
        return int(self.rng.choice(ties))

    def observe(self, s, action, reward, step, initial_end=False):
        self.all_obs[s].append((int(action), int(reward)))
        self.recent[s].append((int(action), int(reward)))
        if self.mode != "episodic_patch":
            return
        if step == initial_end:
            mapping = np.array([self._map_from(i, self.all_obs[i]) for i in range(STATES)], dtype=np.int64)
            self.archive.append(mapping.copy())
            self.latest_mapping = mapping.copy()
            return
        if not self.archive or step < initial_end:
            return
        obs = list(self.recent[s])
        if len(obs) < MIN_EVIDENCE:
            return
        all_scores = [log_likelihood(obs, a) for a in range(ACTIONS)]
        best_action = int(np.argmax(all_scores))
        candidate_actions = sorted(set(int(m[s]) for m in self.archive))
        self.comparisons += len(candidate_actions) + ACTIONS
        best_existing_score = max(log_likelihood(obs, a) for a in candidate_actions)
        log_bf = all_scores[best_action] - best_existing_score
        if best_action not in candidate_actions and log_bf >= LOG_BF_THRESHOLD:
            # 自动创建局部补丁：复制最近快照，只修改被反馈证据支持的状态。
            new_mapping = self.archive[-1].copy()
            new_mapping[s] = best_action
            self.archive.append(new_mapping)
            self.latest_mapping = new_mapping
            self.patch_count += 1

    def memory_bytes(self):
        if self.mode == "cumulative_table":
            # 每条(action,reward)用两个字节计。
            return sum(len(x) for x in self.all_obs) * 2
        if self.mode == "sliding_table":
            return sum(len(x) for x in self.recent) * 2
        return sum(m.nbytes for m in self.archive) + sum(len(x) * 2 for x in self.recent)

class MLPAgent:
    def __init__(self, seed):
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2**32-1))
        self.model = nn.Sequential(nn.Linear(STATES + ACTIONS, 32), nn.ReLU(), nn.Linear(32, 1))
        self.opt = torch.optim.Adam(self.model.parameters(), lr=0.01)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    def _features(self, s, a):
        x = np.zeros(STATES + ACTIONS, dtype=np.float32)
        x[s] = 1.0
        x[STATES + a] = 1.0
        return torch.from_numpy(x)

    def scores(self, s):
        xs = torch.stack([self._features(s, a) for a in range(ACTIONS)])
        with torch.no_grad():
            return self.model(xs).squeeze(-1).numpy()

    def predict(self, s):
        return int(np.argmax(self.scores(s)))

    def observe(self, s, action, reward):
        x = self._features(s, action).unsqueeze(0)
        y = torch.tensor([[float(reward)]], dtype=torch.float32)
        self.opt.zero_grad()
        loss = self.loss_fn(self.model(x), y)
        loss.backward()
        self.opt.step()
        self.updates += 1

    def memory_bytes(self):
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

def make_environment(seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(0, ACTIONS, size=STATES, dtype=np.int64)
    B = A.copy()
    changed_B = rng.choice(STATES, size=8, replace=False)
    for s in changed_B:
        choices = [a for a in range(ACTIONS) if a != int(A[s])]
        B[s] = int(rng.choice(choices))
    C = B.copy()
    unchanged = [s for s in range(STATES) if s not in set(changed_B.tolist())]
    changed_C = rng.choice(unchanged, size=2, replace=False)
    for s in changed_C:
        choices = [a for a in range(ACTIONS) if a != int(B[s])]
        C[s] = int(rng.choice(choices))
    return A, B, C, changed_B.tolist(), changed_C.tolist()

def run_one(seed, split, out_rows, trajectory_rows, interaction_rows):
    A, B, C, changed_B, changed_C = make_environment(seed)
    phase_maps = [A, B, C, A]
    phase_lengths = [INITIAL_STEPS, PHASE_STEPS, PHASE_STEPS, PHASE_STEPS]
    total_steps = sum(phase_lengths)
    # 所有算法共享同一状态序列与奖励噪声；算法看不到阶段名或阶段边界。
    env_rng = np.random.default_rng(seed + 900_000)
    states = env_rng.integers(0, STATES, size=total_steps)
    flips = env_rng.random(total_steps) < NOISE

    agents = {}
    for mi, method in enumerate(METHODS):
        if method == "mlp":
            agents[method] = MLPAgent(seed * 31 + mi + 7)
        else:
            agents[method] = TableAgent(method, seed * 31 + mi + 7)

    phase_acc = {m: [] for m in METHODS}
    recovery = {m: None for m in METHODS}
    stable_recovery = {m: 0 for m in METHODS}
    phase_prediction_series = {m: [] for m in METHODS}

    start = 0
    for phase_i, (phase_name, target, phase_steps) in enumerate(zip(PHASES, phase_maps, phase_lengths)):
        for local_t in range(phase_steps):
            global_t = start + local_t
            s = int(states[global_t])
            flip = bool(flips[global_t])
            for method in METHODS:
                agent = agents[method]
                if method == "mlp":
                    if agent.rng.random() < EPSILON:
                        action = int(agent.rng.integers(ACTIONS))
                    else:
                        action = agent.predict(s)
                else:
                    if agent.rng.random() < EPSILON:
                        action = int(agent.rng.integers(ACTIONS))
                    else:
                        action = agent.predict(s)
                reward = int((action == int(target[s])) != flip)
                if method == "mlp":
                    agent.observe(s, action, reward)
                else:
                    agent.observe(s, action, reward, global_t + 1, INITIAL_STEPS)
                interaction_rows.append({
                    "split": split, "seed": seed, "method": method,
                    "global_step": global_t + 1, "phase_for_evaluation_only": phase_name,
                    "state": s, "action": action, "reward": reward,
                    "target_action_for_evaluation_only": int(target[s]),
                    "noise_flip_for_evaluation_only": int(flip)
                })
            # 只在每16步记录一次预测，避免评估开销过大。
            if (local_t + 1) % 16 == 0 or local_t == phase_steps - 1:
                for method in METHODS:
                    agent = agents[method]
                    pred = np.array([agent.predict(s0) for s0 in range(STATES)])
                    acc = float(np.mean(pred == target))
                    phase_prediction_series[method].append((phase_name, local_t + 1, acc))
                    if phase_name == "A_return":
                        # 连续两个评估点均达到门槛，避免单次偶然过线。
                        if acc >= 0.80:
                            stable_recovery[method] += 1
                            if stable_recovery[method] >= 2 and recovery[method] is None:
                                recovery[method] = max(1, local_t + 1 - 16)
                        else:
                            stable_recovery[method] = 0
        # 阶段结束评估：环境标签只用于测试脚本统计。
        for method in METHODS:
            agent = agents[method]
            pred = np.array([agent.predict(s0) for s0 in range(STATES)])
            acc = float(np.mean(pred == target))
            phase_acc[method].append(acc)
            if phase_name == "B_new":
                changed_idx = np.array(changed_B, dtype=int)
            elif phase_name == "C_local":
                changed_idx = np.array(changed_C, dtype=int)
            else:
                changed_idx = np.array([], dtype=int)
            unchanged_idx = np.array([i for i in range(STATES) if i not in set(changed_idx.tolist())], dtype=int)
            changed_acc = float(np.mean(pred[changed_idx] == target[changed_idx])) if len(changed_idx) else None
            unchanged_acc = float(np.mean(pred[unchanged_idx] == target[unchanged_idx])) if len(changed_idx) else None
            if method == "episodic_patch":
                extra = {"snapshots": len(agent.archive), "patches": agent.patch_count,
                         "comparisons": agent.comparisons, "memory_bytes": agent.memory_bytes()}
            elif method == "mlp":
                extra = {"snapshots": 0, "patches": 0, "comparisons": agent.updates,
                         "memory_bytes": agent.memory_bytes()}
            else:
                extra = {"snapshots": 0, "patches": 0, "comparisons": 0,
                         "memory_bytes": agent.memory_bytes()}
            out_rows.append({
                "split": split, "seed": seed, "method": method, "phase": phase_name,
                "accuracy": acc, "changed_region_accuracy": changed_acc,
                "unchanged_region_accuracy": unchanged_acc,
                "changed_B_states": len(changed_B), "changed_C_states": len(changed_C),
                "snapshots": extra["snapshots"], "patches": extra["patches"],
                "decision_or_update_ops": extra["comparisons"], "memory_bytes": extra["memory_bytes"]
            })
        start += phase_steps
    for method in METHODS:
        for phase_name, t, acc in phase_prediction_series[method]:
            trajectory_rows.append({"split": split, "seed": seed, "method": method,
                                    "phase": phase_name, "interactions": t, "accuracy": acc})
    return {"seed": seed, "phase_accuracy": phase_acc, "recovery": recovery,
            "changed_B": changed_B, "changed_C": changed_C}

def run_stable_control(seed, split, rows, interaction_rows):
    A, _, _, _, _ = make_environment(seed + 123456)
    rng = np.random.default_rng(seed + 987654)
    states = rng.integers(0, STATES, size=INITIAL_STEPS + PHASE_STEPS * 3)
    flips = rng.random(INITIAL_STEPS + PHASE_STEPS * 3) < NOISE
    for mi, method in enumerate(METHODS):
        if method == "mlp":
            agent = MLPAgent(seed * 43 + mi + 17)
        else:
            agent = TableAgent(method, seed * 43 + mi + 17)
        for t in range(INITIAL_STEPS + PHASE_STEPS * 3):
            s = int(states[t])
            if agent.rng.random() < EPSILON:
                action = int(agent.rng.integers(ACTIONS))
            else:
                action = agent.predict(s)
            reward = int((action == int(A[s])) != bool(flips[t]))
            if method == "mlp":
                agent.observe(s, action, reward)
            else:
                agent.observe(s, action, reward, t + 1, INITIAL_STEPS)
            interaction_rows.append({
                "split": split, "seed": seed, "method": method,
                "global_step": t + 1, "phase_for_evaluation_only": "stable_A",
                "state": s, "action": action, "reward": reward,
                "target_action_for_evaluation_only": int(A[s]),
                "noise_flip_for_evaluation_only": int(flips[t])
            })
        pred = np.array([agent.predict(s0) for s0 in range(STATES)])
        rows.append({"split": split, "seed": seed, "method": method, "phase": "stable_A",
                     "accuracy": float(np.mean(pred == A)), "changed_region_accuracy": None,
                     "unchanged_region_accuracy": None,
                     "changed_B_states": 0, "changed_C_states": 0,
                     "snapshots": len(agent.archive) if method == "episodic_patch" else 0,
                     "patches": agent.patch_count if method == "episodic_patch" else 0,
                     "decision_or_update_ops": agent.comparisons if method == "episodic_patch" else (agent.updates if method == "mlp" else 0),
                     "memory_bytes": agent.memory_bytes()})

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def main():
    global NOISE, MODEL_NOISE
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test", "all"], default="all")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--noise", type=float, default=NOISE, help="环境反馈翻转概率")
    parser.add_argument("--seed-start", type=int, default=None, help="覆盖测试种子的起点")
    parser.add_argument("--seed-count", type=int, default=None, help="覆盖测试种子的数量")
    args = parser.parse_args()
    NOISE = float(args.noise)
    if not 0.0 <= NOISE < 0.5:
        raise ValueError("--noise 必须在 [0, 0.5) 内")
    MODEL_NOISE = max(NOISE, 0.01)
    os.makedirs(args.outdir, exist_ok=True)
    val_seeds = list(range(1000, 1010))
    test_seeds = list(range(2000, 2020))
    if args.seed_start is not None or args.seed_count is not None:
        if args.seed_start is None or args.seed_count is None or args.seed_count < 1:
            raise ValueError("--seed-start 和 --seed-count 必须同时提供，且数量为正")
        test_seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    splits = []
    if args.split in ("validation", "all"):
        splits.append(("validation", val_seeds))
    if args.split in ("test", "all"):
        splits.append(("test", test_seeds))
    rows, traj, summaries, raw = [], [], [], []
    start_time = time.time()
    for split, seeds in splits:
        for seed in seeds:
            result = run_one(seed, split, rows, traj, raw)
            summaries.append({"split": split, "seed": seed, "recovery": result["recovery"],
                              "changed_B": result["changed_B"], "changed_C": result["changed_C"]})
            run_stable_control(seed, split, rows, raw)
    write_csv(os.path.join(args.outdir, "seed_metrics.csv"), rows)
    trajectory_path = os.path.join(args.outdir, "phase_trajectory.csv")
    write_csv(trajectory_path, traj)
    with open(trajectory_path, "rb") as src, gzip.open(trajectory_path + ".gz", "wb", compresslevel=9) as dst:
        shutil.copyfileobj(src, dst)
    with gzip.open(os.path.join(args.outdir, "interaction_log.csv.gz"), "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0].keys()))
        writer.writeheader()
        writer.writerows(raw)
    with open(os.path.join(args.outdir, "seed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    metadata = {
        "split": args.split, "validation_seeds": val_seeds, "test_seeds": test_seeds,
        "states": STATES, "actions": ACTIONS, "noise": NOISE, "assumed_noise_for_likelihood": MODEL_NOISE, "epsilon": EPSILON,
        "initial_steps": INITIAL_STEPS, "adaptation_phase_steps": PHASE_STEPS,
        "window": WINDOW, "min_evidence": MIN_EVIDENCE,
        "log_bf_threshold": LOG_BF_THRESHOLD, "methods": METHODS,
        "runtime_seconds": time.time() - start_time,
        "notes": "Agent receives state, chosen action and scalar binary reward only. No phase labels or boundary notifications."
    }
    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

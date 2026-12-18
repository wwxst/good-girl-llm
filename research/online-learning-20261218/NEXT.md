# NEXT：在线学习探针 P1 的下一步（2026-12-18）

## 现状

- 探针：`experiment.py`（阶数 1..5 字符 n-gram 插值回退 + Hedge 在线混合）。
- 结果：评估段 7.29 bpc（在线）/ 8.27（冻结），约 75 FLOPs/字符；详见 [REPORT.md](REPORT.md)。

## 下一步（按优先级）

1. **补神经锚点**：在 model-lab 的 decoder-only Transformer 上，用同一份 `examples/foundation/pretraining.txt` 训练字符级小模型（1–5M 参数），记录训练 FLOPs 与验证段 bpc，得到"神经离线 bpc vs FLOPs"参照点，和本探针的 bpc–FLOPs 点放在同一张图上。依赖：model-lab 的 py3.14 venv 装好 torch 2.13（后台进行中）。
2. **改进在线预测器（仍不反向传播）**：
   - PPM 式排除（exclusion）与 Kneser-Ney 平滑；
   - 多类型上下文混合（跳字上下文、词级上下文、字符类别）；
   - 计数衰减/滑动窗口（适应话题漂移，对应评估段分块 bpc 上升的现象）。
3. **在线神经学习器**：每 token 常数算力的在线更新模型（小 GRU / 线性注意力 / fast-weight 联想记忆，逐 token SGD 或局部可塑性），先在 numpy 里实现最小版，测 bpc–累计 FLOPs 曲线，与 P1 和离线锚点同图对比。
4. **判断标准**：若在线神经学习器在 ≥3 个规模上的 bpc–FLOPs 斜率不优于离线 Transformer，则 H2 降级；若斜率更好，再设计更大规模探针。

## 备注

- 所有对比必须同语料、同评估段、同口径；FLOPs 同时给解析估计和实测墙钟。
- 本目录的 `raw.json` 由 `py -3.14 experiment.py > raw.json` 生成，可重跑复现。

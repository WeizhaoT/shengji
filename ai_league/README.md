# DoubleHearts AI 胜利链档案与小组赛工具

本目录用于**永久保留每次成功迭代（晋级）后的 AI 快照**，确保整条“胜利链”完整可追溯、不可篡改，并可直接一键开打循环小组赛。

## 目录结构

- `lineage.json`：胜利链索引（按 `generation` 递增，记录 `parent_id`、快照路径、SHA-256 与晋级战绩）。
- `evo_history.jsonl`：全部历史对抗日志（含晋级与淘汰记录）。
- `champions/<id>/`：胜利链上每一个冠军的不可变冻结快照：
  - `dh_params` 类型：`params.json`（可选含 `module_snapshot.py`）+ `manifest.json`
  - `module` 类型（如未来 DMC/RL/混合模型）：`agent.py`（可选含 `weights.*`）+ `manifest.json`
- `baselines/`：历史参考 AI（未按 1,000 局协议晋级，仅作对照组表演赛使用，不混入胜利链）。
- `tournaments/`：小组赛 JSON + Markdown 战报。

## 常用命令（在 `web/` 目录下执行）

```bash
# 查看当前胜利链与完整性
python3 -m ai_league.evolve --list

# 校验所有冻结快照的 SHA-256 与父子链
python3 -m ai_league.evolve --verify

# 评估候选 DHParams JSON；若 diff > 0 且 t >= 1.8，自动晋级并保留前代冠军
python3 -m ai_league.evolve --candidate-json path/to/cand.json --games 1000 --worlds 8 --seed-base 20000 --notes "说明"

# 将未来的新算法模块（如 DMC/RL 导出的 numpy 模型）晋级写入胜利链
python3 -m ai_league.evolve --register-module path/to/agent.py --weights path/to/weights.npz --name v2_dmc --eval-json path/to/eval.json --notes "DMC 迭代"

# 对胜利链全部 AI 开打循环小组赛
python3 -m ai_league.group_stage --games 1000 --worlds 8 --seed-base 40000

# 仅在胜利链不足 2 个时（或想对比历史版本时），加入 baselines/ 对照组
python3 -m ai_league.group_stage --include-baselines --games 200 --worlds 8
```

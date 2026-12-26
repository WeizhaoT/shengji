# Shengji AI 胜利链档案与对家配对小组赛工具

本目录严格遵循：**同算法玩家坐对家 `(0,2)` vs `(1,3)`，同一副牌仅 2 种坐法**（`cand_team=0` 与 `cand_team=1` 互换），并永久保留胜利链上每一个晋级冠军快照。

## 目录结构

- `lineage.json`：胜利链索引（按 `generation` 递增，含 `parent_id`、`sha256` 校验与 `eval_vs_parent`）。
- `evo_history.jsonl`：全部对抗历史记录（含晋级与未晋级版本）。
- `champions/<id>/`：不可变冻结快照。
- `tournaments/`：循环小组赛 JSON + Markdown 战报。

## 常用命令（在 `web/` 目录下执行）

```bash
# 查看/校验证据链
python3 -c "from sj_league.registry import list_winning_chain, verify_chain; print(verify_chain()); print([e['id'] for e in list_winning_chain()])"

# 双 AI 对家配对评测（每副牌 2 种坐法）
python3 -m sj_league.arena --champ shengji_ai --cand shengji_ai_v5 --deals 100 --seed-base 100 --seconds 0.15 --workers 8

# 对胜利链全部 AI 开打循环小组赛（同算法坐对家，每副牌 2 种坐法）
python3 -m sj_league.group_stage --deals 60 --seed-base 1000 --seconds 0.5
```

# 给 AI agent 的说明

这个仓库有两个网页牌局游戏和它们的 AI：拱猪牵羊（代码里叫 `dh`）和升级（`sj`），默认都是两副牌。所有命令都在仓库根目录执行。

## 要用 AI 出牌：从 `best_ai.py` 开始

不要自己挑模块或网络文件。仓库里有很多旧版本（`shengji_ai.py`、`shengji_ai_v3.py`–`v7.py`、`advanced_ai.py` 里的 `_v1` 函数、`ai_league/` 和 `sj_league/`），它们只供对比，都比下面两种弱。

```python
import best_ai

ai = best_ai.load("dh")              # 最强：网络 + 搜索。升级用 "sj"
classic = best_ai.load("dh", "classic")  # 最强的传统 AI：只有搜索，也是游戏服务器现在用的
ids = ai.play(room, seat)            # 返回要出的 card_id，交给 room.submit_play(seat, ids)
```

| 游戏 | 种类 | 实现 | 在训练工具里的名字 | 对打结果（± 为一个标准误） |
|---|---|---|---|---|
| 拱猪 | **最强**（深度学习） | `models/dh_net.npz` + `dh_ai_v2.py` 的搜索 | `@dh_best` | 比传统 AI 每局多 **48 ± 10 分** |
| 拱猪 | 传统 | `dh_ai_v2.py` | `@dh_classic` | 见 `models/models.json` |
| 升级 | **最强**（深度学习） | `models/sj_net.npz` + `shengji_ai_v8.py` 的搜索 | `@sj_best` | 比传统 AI 每局多升 **0.044 ± 0.022 级** |
| 升级 | 传统 | `shengji_ai_v8.py` | `@sj_classic` | 见 `models/models.json` |

各阶段的方法都是 `方法(room, seat)`，返回 `card_id` 列表，空列表表示不亮或不叫：

| 阶段 | 拱猪 | 升级 |
|---|---|---|
| 首墩之前 | `trade` 换牌，`expose` 亮牌 | `call` 叫主，`bury` 埋底 |
| 出牌 | `play` | `play` |

网络只负责出牌（升级还负责猜暗牌）。首墩之前的决定，两种 AI 用的是同一套代码。

### 安装和自检

```bash
pip install -r requirements.txt
python best_ai.py          # 核对网络文件，每种 AI 各打一副牌，约 1 分钟；全部显示 OK 才算可用
```

- 网络版需要 numpy，**不需要 torch 和 GPU**。传统版只用标准库。
- 需要 C 编译器（macOS 和 Linux 的 `cc`；Windows 装 MinGW-w64 并设 `$env:CC = "gcc"`）。首次运行会自动编译搜索程序。没有编译器也能运行，但会慢得多；升级是限时搜索，所以还会变弱；拱猪的换牌会退回旧规则。自检会提示这种情况。

### 使用时注意

- `load` 一次后反复使用，不要每步都重新读网络。不同线程各用各的实例。
- 每步耗时：拱猪约 0.05 秒，换牌约 1 秒；升级默认 0.15 秒。升级可以给更多时间：`best_ai.load("sj", sec=2)`。上表的升级结果是在 0.15 秒下测的。
- 在服务器里要放进线程，并传入牌局的副本，做法见 `server.py` 的 `_snapshot_search`。**游戏服务器目前用的是传统版**，网络版还没有接入。
- AI 只读取该座位有权看到的信息。不要把 `fast` 当对手或拿来出牌：它是搜索内部用的规则，会用到少量暗牌信息。
- 完整的一局怎么跑：

```python
from training import env
import best_ai

agents = [best_ai.load("sj")] * 4
room = env.new_room("sj", seed=1)
env.prepare(room, agents)            # 拱猪：换牌、亮牌；升级：叫主、埋底
print(env.play_out(room, agents))    # 打到底，返回各座位的结果
```

## 要训练或改进 AI

先读 [`training/TRAINING_GUIDE.md`](training/TRAINING_GUIDE.md)，尤其是第 2 节：哪些方法已经试过、结果如何。

- 从现有网络接着训练：`--init models/dh_net.npz`。
- 对打：`python -m training.evaluate --game dh --a "blend:training/runs/新网络/best.npz?w=0.5" --b "@dh_best" --deals 400`。新 AI 必须赢过 `@dh_best` / `@sj_best`，只赢旧版不算。升级先比级数，级数相同才比得分。
- 要替换最强版本，须在**没用过的牌局**（换一个 `--offset`）上确认更强，再一起更新 `models/` 里的网络、`models/models.json` 的校验值和结果、`training/agents.json`，以及上面的表格。最后运行 `python -m unittest test_best_ai`。
- 不要修改 `ai_league/champions/`、`sj_league/champions/`，以及 `training/final_tests.jsonl` 的已有内容。

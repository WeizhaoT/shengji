# 给 AI agent 的说明

这个仓库有两个网页牌局游戏和它们的 AI：拱猪牵羊（代码里叫 `dh`）和升级（`sj`），默认都是两副牌。所有命令都在仓库根目录执行。

## 要用 AI 出牌：从 `best_ai.py` 开始

不要自己挑模块或网络文件。仓库里有很多旧版本（`shengji_ai.py`、`shengji_ai_v3.py`–`v17.py`、`advanced_ai.py` 里的 `_v1` 函数、`ai_league/` 和 `sj_league/`），它们只供对比，没有一个比下面列为最强的更强。

```python
import best_ai

ai = best_ai.load("dh")              # 最强：网络 + 搜索。升级用 "sj"
classic = best_ai.load("dh", "classic")  # 最强的传统 AI：只有搜索
ids = ai.play(room, seat)            # 返回要出的 card_id，交给 room.submit_play(seat, ids)
```

| 游戏 | 种类 | 实现 | 在训练工具里的名字 | 对打结果（± 为一个标准误） |
|---|---|---|---|---|
| 拱猪 | **最强**（深度学习） | `dh_ai_v5.py`：和 v4 一样，只是推演网络换成 `models/dh_playout_net_v5.npz`，它另外按每种出法的后果打分 | `@dh_best` | 比 v4 每局多 **33 ± 14 分**（400 副）；比 `@dh_previous` 多 **199 ± 33 分**（100 副） |
| 拱猪 | v4（深度学习） | `dh_ai_v4.py`：推演、换牌、亮牌都由 `models/dh_playout_net_v4.npz` 决定，再按 `dh_experience.py` 的经验规律和真人习惯（`models/dh_human_net.npz`）修正 | `@dh_v4` | 比 `@dh_previous` 每局多 131 ± 21 分（200 副）；比用同一推演网络的 v3 多 29 ± 13 分（400 副） |
| 拱猪 | v3（深度学习） | `dh_ai_v3.py`：推演时四家都由 `models/dh_playout_net.npz` 出牌 | `@dh_v3` | 比 `@dh_previous` 每局多 64 ± 17 分；换上 v4 的推演网络后多 132 ± 17 分 |
| 拱猪 | 上一版默认（深度学习） | `dh_ai_net.py`：`models/dh_net.npz` + `dh_ai_v2.py` 的搜索 | `@dh_previous` | 比传统 AI 每局多 48 ± 10 分 |
| 拱猪 | 传统 | `dh_ai_v2.py` | `@dh_classic` | 见 `models/models.json` |
| 升级 | **最强**（深度学习） | `shengji_ai_v18.py`：v17 加上第四个推演小网络（权重在 `sj_many_weights.h`）：推演里有人领拖拉机或甩牌、而跟牌的人这门不够时，由它决定垫什么、毙不毙，以前用手写规则 | `@sj_best` | 按游戏的每步 2.2 秒：对 v17 +0.022 ± 0.014 级、**+1.2 ± 0.5 分**（1,200 副新牌），对 v16 +0.008 ± 0.018 级、+1.3 ± 0.7 分（600 副新牌）；每步固定推演 300 副时对 v17 +0.054 ± 0.019 级、+2.1 ± 0.7 分（600 副） |
| 升级 | v17（深度学习） | `shengji_ai_v17.py`：v16 加上新的打分：把模拟终局得分的误差算进去，每 100 分另当 1 级，埋底用同样的打分来选 | `@sj_v17` | 对 v16 每局 **+1.3 ± 0.4 分**，级数持平（+0.003 ± 0.011）（按游戏的每步 2.2 秒，1,500 副新牌）；时间短时级数也有优势：+0.032 ± 0.012 级、+1.8 ± 0.4 分（1,500 副）；各 100 副：对 v15 +0.07 ± 0.05 级、+4.8 ± 1.8 分，对 v10＋网络 +0.26 ± 0.05 级、+11.3 ± 2.0 分 |
| 升级 | v16（深度学习） | `shengji_ai_v16.py`：v15 加三处修正：队友应 A 时给的信号算数，副牌 A 只在能埋绝那一门时才埋，缺门时应两张牌多比较几种出法（`sj_discards.py`） | `@sj_v16` | 对 v15 每局 −0.002 ± 0.011 级（两场共 1,400 副），**分不出高下**；它改掉了真人指出的错误，当过 2026-12-31 深夜到次日的默认 |
| 升级 | v15（深度学习） | `shengji_ai_v15.py`：推演时由三个小网络出牌（`sj_nets.h`，权重编译在 C 程序里），加上 `models/sj_net_v10.npz` 对每种出法的意见和对暗牌的猜测；埋底也用推演来选（`sj_bury.py`） | `@sj_v15` | 比 `@sj_previous` 每局多升 **0.258 ± 0.027 级、多得 9.9 ± 1.0 分**（每步 1.2 秒，400 副）；比 v14 多 0.061 ± 0.018 级（800 副） |
| 升级 | 传统 | `shengji_ai_v15_classic.py`：v15 不带大网络 | `@sj_classic` | 比 v14 传统版每局多升 0.050 ± 0.029 级（每步 0.6 秒，300 副）；v14 传统版比 v10 多 **0.138 ± 0.027 级**（每步 1 秒，300 副） |
| 升级 | 更早的默认（深度学习） | `shengji_ai_net.py`：v10 的搜索 + `models/sj_net_v10.npz` | `@sj_previous` | 比 v10 每局多升 **0.117 ± 0.028 级**（每步 1 秒，300 副）、0.127 ± 0.030 级（每步 0.15 秒，另外 300 副） |

各阶段的方法都是 `方法(room, seat)`，返回 `card_id` 列表，空列表表示不亮或不叫：

| 阶段 | 拱猪 | 升级 |
|---|---|---|
| 首墩之前 | `trade` 换牌，`expose` 亮牌 | `call` 叫主，`bury` 埋底 |
| 出牌 | `play` | `play` |

拱猪 v5 的换牌和亮牌也由网络推演决定；传统版和 `@dh_previous` 用 `dh_ai_v2.py` 的规则推演。升级的叫主，两种 AI 用的是同一套代码；埋底也是，只是 v16 起多一条不乱埋 A 的规则，v17 换了打分。大网络只管出牌和猜暗牌。选埋底平均要 1.7 秒、最长约 3 秒（苹果 M4）。

### 安装和自检

```bash
pip install -r requirements.txt
python best_ai.py          # 核对网络文件，每种 AI 各打一副牌，约 1 分钟；全部显示 OK 才算可用
```

- 网络版需要 numpy，**不需要 torch 和 GPU**。传统版只用标准库。
- 需要 C 编译器（macOS 和 Linux 的 `cc`；Windows 装 MinGW-w64 并设 `$env:CC = "gcc"`）。首次运行会自动编译搜索程序。没有编译器也能运行，但会慢得多；升级是限时搜索，所以还会变弱；拱猪的换牌会退回旧规则。自检会提示这种情况。

### 使用时注意

- `load` 一次后反复使用，不要每步都重新读网络。不同线程各用各的实例。
- 每步耗时（苹果 M4 单核）：拱猪 v5 出牌平均 0.35 秒，最长约 2 秒，换牌约 2.3 秒，亮牌约 0.3 秒；传统版平均约 0.1 秒。升级默认每步最多 0.15 秒，给更多时间会更强：`best_ai.load("sj", sec=2)`。电脑太忙、到时间还没模拟够（每秒时限不到 45 副）时，v15 到 v18 会继续想，最多到时限的 3 倍。
- 在服务器里要放进线程，并传入牌局的副本，做法见 `server.py` 的 `_snapshot_search`。
- **游戏里实际用的**就是两种最强版：拱猪 [`dh_ai_v5.py`](dh_ai_v5.py)（2026-12-31 起），升级 [`shengji_ai_v18.py`](shengji_ai_v18.py)（2027-01-01 起，每步最多 2.2 秒）。缺 numpy、网络文件损坏、不是两副牌（拱猪还包括改过计分）时，自动改用较旧的版本。用环境变量换版本：`DH_BOT_VERSION=v4`（上一版默认）、`net`、`v3`、`v2`（传统版）；`SHENGJI_BOT_VERSION=v16`（上一版默认）、`v17`、`v15`、`net`、`v15_classic`（最强传统版）、`v10`、`v9`、`v8` 等。v3 不要设为默认：它的推演网络有盲点，例如会主动领 A♠ 收猪，2026-12-29 因此被用户换下。**换默认版本要先问用户。**
- 几个 AI 可以在不同线程里同时用 `dh_ai_v5` 或 `shengji_ai_v18`：只共享只读的程序和权重。
- **拱猪的托管不是 AI**：玩家托管或超时后，由 `auto_play.autopilot_double_hearts` 按固定规则从大到小出牌，故意不动脑，让不在场的玩家吃亏。不要改成调用 AI；AI 只用于界面上的「测试」。
- **看四个 AI 对打**：在服务器管理页点「4-Bot 测试服」，或运行 `python server.py --game shengji --bots 1200`（拱猪用 `double_hearts`；1200 是每步至少几毫秒），再打开该端口的网页。网页只能观看：显示每个 bot 的 AI 版本（`advanced_ai.bot_version`；缺编译器或网络、改用较弱的 AI 时会注明）和全部手牌，点头像换视角，可以暂停和回放每一手；左侧「AI 版本」可以给四个 bot 各选一个版本（`advanced_ai.bot_choices`），从下一手起生效，只影响这张桌子；没人看时牌局停住。bot 只收到自己座位的信息，见 `bot_table.py`。
- **查某一手为什么这样出**：`logs/*.jsonl` 里每局记下 AI 版本（`botVersion`），每手记下 AI 选的牌、用时和升级模拟的副数（`ai`）。副数很少说明当时电脑太忙，那一手不能代表 AI 的水平。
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

先读 [`training/AI_HISTORY.md`](training/AI_HISTORY.md)：每一版怎么来的，哪些路走不通，现在停在哪里，用户定过哪些规矩。再读 [`training/TRAINING_GUIDE.md`](training/TRAINING_GUIDE.md)，尤其是第 2 节：全部试验的数字。

- 拱猪的推演小网络：`python -m training.dh_facts --data 标签文件夹 --init models/dh_playout_net_v5.npz --out 新网络.npz`（v4 及更早的网络用 `training.playout_net`）。
- 升级的推演小网络：`python -m training.sj_nets --data 标签文件夹 --out sj_nets_weights.h`（先备份旧文件；换了权重，C 程序会自动重新编译）。加 `--many 文件` 训练 v18 的第四个网络。标签要用最新一版 AI 的推演来打（`python -m training.sj_label`），旧标签训练不出更强的网络。
- 从现有大网络接着训练：`--init models/dh_net.npz`（升级用 `models/sj_net_v10.npz`；`models/sj_net.npz` 是旧网络，只为重现旧结果保留）。
- 对打：`python -m training.evaluate --game sj --a "module:新模块?sec=1.2" --b "@sj_best?sec=1.2" --deals 400`（拱猪：`--game dh`，不写 `sec`）。升级要试新的大网络，就把它放进 v18 的搜索：`--a "module:shengji_ai_v18?sec=1.2&net=training/runs/新网络/best.npz"`。新 AI 必须赢过 `@dh_best` / `@sj_best`，只赢旧版不算。升级先比级数；用户要求新版级数不能变差（估计值为正），同时得分要明显增加。
- 要替换最强版本，须在**没用过的牌局**（换一个 `--offset`）上确认更强，再一起更新 `models/` 里的网络、`models/models.json` 的校验值和结果、`training/agents.json`、`training/versions.json`（监测页上的版本历史：加一个版本和它的对打结果；默认换了就移动 `now`），以及上面的表格。最后运行 `python -m unittest test_best_ai test_dh_ai_net test_dh_ai_v3 test_dh_ai_v4 test_dh_ai_v5 test_shengji_ai_net test_shengji_ai_v12 test_shengji_ai_v13 test_shengji_ai_v14 test_shengji_ai_v15 test_shengji_ai_v16 test_shengji_ai_v17 test_shengji_ai_v18 test_training`。
- 搜索只会从候选列表里选牌。要改候选，拱猪改 `dh_plays.py`，升级改 `sj_plays.py`，然后运行 `python -m unittest test_dh_plays test_sj_plays`。
- 不要改 `dh_ai_v2.py` 的打法：它是拱猪的固定基准。改进版请另建文件（`dh_ai_v3.py`、`dh_ai_v4.py`、`dh_ai_v5.py` 就是这样来的）。
- 不要修改 `ai_league/champions/`、`sj_league/champions/`，以及 `training/final_tests.jsonl` 的已有内容。

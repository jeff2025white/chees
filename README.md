# 中国象棋助手

两个界面共用同一套自研引擎：

1. **截图分析** `ui/app.py`：打开图片或 **自动监听** → 识别 → 搜索最佳着法 → 在图上标注推演
2. **人机对弈** `ui/play.py`：红方（下方）对电脑，右侧拉杆是棋力档（与分析页同一套）

两侧底部有互跳按钮；对弈进行中若无显式放行，直接启动分析窗会被 `.play_session.lock` 拦住（避免其它进程抢开窗口）。

### 自动监听（截图分析 · Windows）

右侧「自动监听」按钮：找到标题含「手游助手」的窗口并置前，后台每 0.5 秒截客户区一帧（计算中也继续截，只是不重复开搜）：

1. 墨迹检测默认关。打开后，`detect_board_fx` 把中部墨云/吃/将军等特效帧跳过（不识别、不落盘）
2. `analyze_array` 内存识别（不先落盘）。格网按客户区尺寸在 782×1332 与 722×1225 两套标定间自动切换
3. 棋盘判定：`grid_str` 同时含红帅 `K` 与黑将 `k` 才算有棋盘（首页/结算页跳过）
4. 我方棋子或全盘相对上次开搜有变化才计算。行棋方判定默认开：判为对方行棋时不搜。自动监听不播放落子音效
5. 算的过程中画面仍在刷新；局面再变会打断上一轮并另开搜索。算完用 `annotate` 覆盖预览。界面只追加一行 `#序号`，同一序号的完整记录写入 `logs/moves.log`。标准开局会标成【开局】，并另起一份落盘后从 `#1` 重计。旧局留在 `logs/moves.1.log`，再上一局在 `logs/moves.2.log`；满 3 份时丢掉最旧的
6. 截图默认**不落盘**；右侧「自动截图」拉杆 >0 时写入 `images/auto/`，只保留最近 N 张（上限 50）。着法日志与截图无关，每次算出着法都会写入

手动「打开图片」+「计算」仍可用；监听中会禁用打开/计算，点「停止监听」退出。特效扫描：`python test/detect_fx_overlay.py images/`。

## 日志

界面滚动日志和落盘日志用同一个 `#序号`，分工不同。着法核对技能和着法理由技能都按这个序号读落盘记录。

| | 界面滚动日志 | 落盘 `logs/moves.log` |
|---|---|---|
| 用途 | 盯异常 | 事后分析算法 |
| 正常算出一步 | 一行：`#12  车三进二 (g8g10)  +17.50  完成12  131ms` | 同一 `#12` 的完整记录 |
| 写入内容 | 着法、分数、完成深度、引擎耗时 | 序号、双方棋子及落点、10×9 网格、FEN、着法、推演、棋力档 / 残局加成 / 目标深度 / 完成深度 / 停止原因、耗时、每一层耗时、节点数 |
| 另写一行 | 计算失败、识别未通过、无着法、无棋盘、截图或识别异常、尺寸不符、上一轮被新局面打断 | 识别未通过时多一行「校验  未通过」 |
| 不写 | 截图 / 识别分段耗时、局面未变、对方行棋、开始计算的长说明 | 被打断、尚未算出的一轮 |

同一盘里，序号从文件已有的最大 `#N` 接着编，重启后界面对得上文件。检测到标准开局（棋子布局与开局局面一致，红黑谁在下都行）时，界面一行和落盘记录都带 `【开局】`，当前局另起为 `logs/moves.log` 的 `#1`。上一局挪到 `logs/moves.1.log`，再上一局在 `logs/moves.2.log`。一共留 3 份，再开新局就覆盖最旧的那份。同一盘开局被重复记到时，只重写当前这份。`*.log` 不进 git。截图是否保存由「自动截图」拉杆决定，与这份着法日志无关。

## 运行

```bash
python ui/app.py          # 截图分析（1500×1500）
python ui/play.py         # 人机对弈
python test/batch_run.py  # 批量处理 images/，输出到 images/annotated/
python -m engine          # 引擎命令行
```

依赖：`opencv-python`、`numpy`、`pillow`、`tkinter`。兵种 CNN（推荐）：`pip install torch`（见 `[project.optional-dependencies] ml`）。

### 兵种 CNN（可选，准确率更高）

```bash
pip install torch
python tools/export_piece_dataset.py --clear
python tools/train_piece_classifier.py --epochs 25
# 权重写入 engine/models/piece_cls.pt；未安装 torch 或无权重时自动回退模板 OCR
```

**macOS 注意**：系统自带 `/usr/bin/python3` 的 Tcl/Tk 8.5 在新系统上会**整窗白屏**。请安装 Homebrew 的 `python-tk`（如 `brew install python@3.14 python-tk@3.14`）。`ui/play.py` / `ui/app.py` 检测到旧 Tk 时会自动切到 `/opt/homebrew/bin/python3*`。

### Cython 搜索核（唯一搜索路径）

`search()` 只走 `engine._xiangqi`。扩展未编译或无法导入时直接报错，并提示重新执行上面的编译命令。已经运行的界面需重启才能加载新编译的扩展。

```bash
pip install 'Cython>=3.0'
python setup.py build_ext --inplace   # 生成 engine/_xiangqi*.so（macOS/Linux）或 .pyd（Windows）
python test/bench_native.py --depth 4
```

- **macOS / Linux**：需系统 C 编译器（Xcode CLT / gcc）
- **Windows**：需 [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)（MSVC）
- 对照：`from engine import native_available` → `True` 表示已加载原生核

## 数据流

```
截图 PNG / 自动监听帧
  └─ analyze_image / analyze_array
        ROI → 按客户区选格网 → detect_pieces → occupy → enrich → infer(CNN/模板)
        └─ decide_position(grid, side=view_side, view_side=view_side, …)
              （残局只放宽时间，深度仍是棋力档）
              └─ annotate() → 兵种字 + 前三手（有则画，无外包黑框）

对弈（无识别）
  └─ Board / 人机走子
        └─ decide_position(fen=..., side="black", view_side="red",
                           top_n=0, fill_pv=False)
```

`ui/app.py` / `ui/play.py` 均在后台线程算棋，结果经 `queue.Queue` 回主线程。搜索本身单线程，同一时间只有一路。自动监听另有截图循环线程；计算中仍每 0.5 秒截一帧，局面已变才另开搜索。

## 模块职责

| 文件 | 职责 | 改动时注意 |
|---|---|---|
| `engine/constants.py` | 棋盘尺寸、棋子编码、`PIECE_VALUE` | 大写=红、小写=黑 |
| `engine/board.py` | 棋盘、`apply`/`undo`、Zobrist；增量 `base_score` / `piece_count` | `sq = row*9 + col` |
| `engine/movegen.py` | 走子规则、合法性；马/象落点预计算 | 飞将、炮架在这里 |
| `engine/evaluate.py` | `evaluate`：有价值网络时用网络叶子分，并计入行棋方一步能兑现的吃子 | 手写路径才改 PST / 开局出子；`threat_delta` 须与原生核一致 |
| `engine/value_net.py` | 红黑双累加器；位置分相对子力 ±300 | 权重 `engine/models/value_net.bin`；`NET_POS_CAP` 须与 `ext/evaluate.pxi` 一致 |
| `engine/quiet_prior.py` | 安静着 from-to 排序加分，上限 64 | 权重 `engine/models/quiet_prior.bin`；缺文件为 0 |
| `engine/search.py` | 单线程 Negamax；只调用 `engine._xiangqi`，扩展缺失则报错 | `top_n`/`fill_pv` 控制复核与 PV |
| `ext/_xiangqi.pyx` | Cython 搜索核（Board/着法/评估/搜索） | `setup.py build_ext --inplace` |
| `engine/book.py` | 开局库 | 命中后第 1 手用库，分析路径再续搜补 PV |
| `engine/notation.py` | ICCS / 中文记谱 | |
| `engine/explain.py` | 着法理由、标签 | 分析页 `reason` |
| `engine/decide.py` | **对外唯一决策入口** | `strength_budget` 定棋力档；残局只放宽时间，深度等于档位；改返回结构同步改 UI |
| `engine/recognize.py` | 识别与标注 | `_BOARD_CALIBS` 按客户区自动切换；圆检→吸附→格心 enrich；`annotate` 无外包黑框 |
| `engine/piece_model.py` | 兵种 TinyCNN（Torch）加载/批量推理 | 权重 `engine/models/piece_cls.pt` |
| `engine/piece_ocr.py` | 兵种分配：CNN 优先，模板回退；配额/校验修补 | 超配额清空为 `.`，禁止改判其它兵种 |
| `engine/fx_overlay.py` | 中部特效脏帧检测 | 自动监听跳过；`test/detect_fx_overlay.py` |
| `ui/app.py` | 截图分析 / 自动监听 | 棋力档走 `strength_budget`；监听仅 Windows。界面日志只留 `#序号` 与异常 |
| `ui/move_log.py` | 着法落盘 `logs/moves.log` | 序号与界面 `#N` 相同；开局另存旧局，最多 3 份；给算法复盘，不进界面滚动区 |
| `ui/play.py` | 人机对弈界面 | 棋力档与分析页相同；`fill_pv=False`；双方落子各响一声，自动监听不响 |
| `test/test_xiangqi_engine.py` | 引擎回归 | 改引擎后必跑 |
| `test/test_piece_ocr.py` | 兵种 CNN / 开局 GT | 改识别或重训后必跑 |
| `test/test_ui_smoke.py` | 分析界面冒烟 | 改 UI 后建议跑 |
| `test/batch_run.py` | 批量识别+决策 | 改识别后主验证 |

`test/` 下 `diag_*` / `recognize_v*` 等为调试遗留，可忽略。

## 文档

| 文档 | 内容 |
|------|------|
| [docs/phase-strategy.md](docs/phase-strategy.md) | **开局 / 中局 / 残局**策略（库、评估、排序、残局只放宽时间） |
| [docs/decision-logic.md](docs/decision-logic.md) | 决策与搜索全链路 |
| [docs/recognize-logic.md](docs/recognize-logic.md) | 截图识别与标注 |

## 防回退契约（曾反复出错）

完整条文见 `.cursor/rules/xiangqi-side-pv-annotate.mdc`。

1. **我方 = 棋盘下半部** = `view_side`，不是固定红色，也不是「行棋方=我方」。
2. **分析页推演步数 ≈ 迭代深度**：开局库定第 1 手后必须续搜补满；`extract_pv` 在 TT 断开时可浅层续搜。对弈页 `fill_pv=False`，只要最佳一手。
3. **标注必须画前 3 手（有则画）**：我方第 1 手红线红圈蓝终点，对方绿线绿框黄框，我方第 3 手橙红/青蓝垫在下层。先第 3 手、再对方、再我方第 1 手。另画棋盘轮廓（青黄外框）。

截图分析固定：

```python
decide_position(grid=analysis.grid_str,
                side=analysis.view_side,
                view_side=analysis.view_side)
```

人机对弈（电脑执黑）：

```python
decide_position(fen=board.to_fen(), side="black", view_side="red",
                top_n=0, fill_pv=False, max_depth=..., time_limit=...)
```

## 坐标契约

1. **内部**：`row 0 = 黑底`，`row 9 = 红底`，`sq = row*9 + col`
2. **图像 / grid**：`row 0 = 图最上`；黑在下时 `decide` 会先 `mirror_grid`
3. **输出 from/to、pv.steps**：已按 `view_side` 转成图像方向，标注不要再镜像

## 关键接口

```python
analysis = analyze_image(path)
analysis.grid_str / view_side / red_count / black_count / hit

d = decide_position(grid=..., side="red", view_side="red",
                    time_limit=6.0, max_depth=8, top_n=2, fill_pv=True)
# top_n<=0 → 跳过备选复核；fill_pv=False → PV 只跟置换表

d["best_move"]   # chinese, iccs, from/to, score_text, reason, tags, ...
d["pv"]          # iccs/chinese/sides/scores/steps 等长
d["search"]      # depth, nodes, time_ms, score_cp, mate_in, book
d["input"]       # fen, grid, our_side, view_side, side_to_move, in_check

vis = annotate(analysis, d)   # 新图，不改原图
```

`search(board, time_limit, max_depth, top_n=2, fill_pv=True)` 为底层搜索；一般走 `decide_position`。

## 棋力档（界面拉杆）

对弈页和截图分析共用 `strength_budget()`。拉杆 2–12，深度等于档位，时间上限随档位增加。算完该深度就返回，不会为了用满时间空等。

| 棋力 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 时间上限 | 1s | 2s | 4s | 8s | 16s | 32s | 60s | 90s | 120s | 150s | 180s |

引擎按「上一层 ×3」预估是否继续加深；日志里的「完成」是实际达到的层数。预算不够时完成层会小于棋力档。
`piece_count≤20` 时只放宽时间（≤20 ×2，≤16 ×4，≤12 ×8）。放大后不超过 90s；棋力档已经更长时不再压短。

## 标注样式

`annotate()`（前三手有则画）：

- 兵种文字：格角中文（红/黑字色）；**不画**棋子外包黑框
- 棋盘轮廓：青黄粗外框 + 四角角标（识别格网半格外扩）
- 我方第 1 手 `pv.steps[0]`：红线 + 红圈起点 + 蓝圈终点（最上层）
- 对方 `pv.steps[1]`：绿线 + 绿框起点 + 黄框终点
- 我方第 3 手 `pv.steps[2]`：橙红线/圈 + 青蓝终点（垫在最下）
- 绘制顺序：第 3 手 → 对方 → 我方第 1 手。颜色是走位样式，与棋子红黑无关（BGR）

## 常见修改

| 想改什么 | 去哪里 |
|---|---|
| 识别占用 / 网格 | `recognize.py`：`_BOARD_*` 固定布局；`detect_pieces` → `occupy_from_pieces` → `enrich_occupancy_cell_masks` |
| 兵种推断 | `infer_pieces()` + `piece_ocr`（**Torch CNN 优先**，回退模板）；`tools/export_piece_dataset.py` + `tools/train_piece_classifier.py` → `engine/models/piece_cls.pt` |
| 评估棋力 | `value_net.bin` / `quiet_prior.bin`（`tools/train_value_net.py`、`tools/train_quiet_prior.py`）；叶子分相对子力的偏移上限是 `NET_POS_CAP`（须与原生核一起改）；缺网络时才改 `evaluate.py` 手写项；`decide.py` 的 `strength_budget` 与残局时间；`book.py`。阶段说明见 `docs/phase-strategy.md` |
| 分析 UI | `ui/app.py` |
| 对弈 UI / 棋力拉杆 | `ui/play.py`（与分析页共用 `strength_budget`，默认档 9） |

## 测试

```bash
python -m unittest test.test_quiet_prior test.test_value_net test.test_xiangqi_engine
python test/test_piece_ocr.py        # 兵种 CNN / 开局 GT（需 torch + piece_cls.pt）
python test/test_ui_smoke.py         # 分析界面冒烟 → images/annotated/ui_window.png
python test/batch_run.py             # 批量识别+决策
```

## 已知限制

- 兵种：优先 Torch CNN（`piece_cls.pt`）；无 torch/无权重回退墨迹+彩色模板。仅近开局（双方 ≥14 子且底线完整）才位置种子；中局禁种子、禁 `@→车`。中局准确率依赖 `test/gt_boards/` 标注量，换皮需重导数据重训。
- 亮棕黑子与木纹难分；底线马位可用间隙修复补漏（已跳出则跳过），中局仍可能漏检占用。
- 棋盘用按客户区自动切换的相对格网（已标定 **782×1332** 与 **722×1225**）；第三种分辨率或带叠加线的图会错位。识别在**原图像素**上做，界面缩放只影响显示。
- 搜索只使用已编译的 Cython 原生核；未编译时 `search()` 报错。棋力档越高，对弈和自动监听都等得越久。
- 「自动监听」仅支持 Windows：置前标题含「手游助手」的窗口，按客户区屏幕截取（DirectX 窗口用 PrintWindow 常黑屏）；监听态占用不变时投票，合法一着时迁移兵种身份。

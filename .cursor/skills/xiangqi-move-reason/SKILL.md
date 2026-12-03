---
name: xiangqi-move-reason
description: >-
  Explain why one Xiangqi move was chosen and whether the logs/moves.log
  record is complete. Use when the user asks 着法理由, 为什么走, 这步什么意思,
  分析#N, 落盘日志某一步, or for a reason from a FEN. Not for judging 送吃 or
  engine bugs (use xiangqi-move-audit).
---

# 解释任意一步的理由

先确认棋局数据是同一盘，再解释这步。数据对不上就停，不要编理由。用户问的是送吃、算错、bug 时，改用 `xiangqi-move-audit`。

我方 = 图下方 = 记录里的「我方」。ICCS 是红方在下的内部坐标。截图分析固定我方先走。

## 步骤

1. 序号走落盘日志，没有序号就用用户给的 FEN 和着法。当前局是 `logs/moves.log`，上一局是 `logs/moves.1.log`，再上一局是 `logs/moves.2.log`。当前文件已是新的【开局】、用户问的是刚才那局时，给脚本加 `--log logs/moves.1.log`。在仓库根目录运行：

```bash
python .cursor/skills/xiangqi-move-reason/scripts/explain_move.py --seq 97
python .cursor/skills/xiangqi-move-reason/scripts/explain_move.py --fen "<FEN>" --move c8i8
```

2. 读脚本输出，不要另写一套核对。
   - `DATA incomplete`：列出 `missing` / `clash`，说明记录不完整。不解释着法。
   - `DATA complete` 或 `DATA fen-only`：用 `REASON` 那一行当理由。
3. 脚本没跑完不要猜。用户没要求改引擎时，只解释，不动代码。

`DATA complete` 表示：我方/对方落点、10 行网格、fen、局面子数、行棋方是同一盘，且着法、深度、耗时都在。推演步数少于完成深度只记在 `pv` 行，不把整条记录判成不完整。

## 理由怎么说

用 `REASON` 的原话。没有吃子、将军或绝杀时，就说引擎不编布局套话，不要补「抢占要道」这类话。

吃子时带上脚本的 `capture`：无保护就是白吃，有保护就是兑子。`landing 对方吃不到` 表示吃完对方不能马上吃回。日志分数和 `子力+N` 差一截时，多出来的是位置分，不要把整分都说成吃到的子。

`pv` 行只说明推演没记全。推演是搜索抽出的一条线，不要说成对方的最佳应着。

## 回复

用中文，先说记录完不完整，再给理由。着法用中文和括号里的 ICCS。

```
记录：完整。我方、对方、网格、fen 是同一盘。

理由：<REASON 的人话>

<一句：谁吃、有没有保护、吃完落点怎样。分数里子力是多少>
```

记录不完整时只写第一段，并写出对不上的两项。

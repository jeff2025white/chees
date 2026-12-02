"""迭代加深 alpha-beta。着法计算只走 Cython 原生核 engine._xiangqi。

对外接口：search(board, time_limit, max_depth) -> SearchOutcome
未编译扩展时 search() 抛出 RuntimeError，并提示 python setup.py build_ext --inplace。
"""

import threading

MATE = 100000
INF = 10 ** 7
MAX_PLY = 64
ASPIRATION = 60
# 长将：比任何子力损失都重，又轻于真正的将死。按步数略减，避免和杀棋分混在一起。
PERP_CHECK = 30000
PERP_SLACK = 512

_NATIVE_MISSING = (
    "未编译原生搜索核 engine._xiangqi。"
    "请在仓库根目录执行：python setup.py build_ext --inplace"
)


def perp_magnitude(ply: int) -> int:
    """长将分的绝对值。越早被判，分越重，但仍落在杀棋分以下。"""
    if ply < 0:
        ply = 0
    if ply > PERP_SLACK:
        ply = PERP_SLACK
    return PERP_CHECK - ply


def is_perp_score(score: int) -> bool:
    """分数是否来自长将（与路径有关，不能写入置换表）。"""
    mag = abs(score)
    return PERP_CHECK - PERP_SLACK <= mag <= PERP_CHECK


def cycle_score(board, ply: int) -> int:
    """局面已经重复时，从行棋方视角给出分数。

    最近这一圈里只有一方步步将军：该方大负分。
    双方都是、或有一步不是将军、或圈里夹着空着：和棋 0。
    """
    n = len(board.hash_stack) - 1
    if len(board.gave_check) != n or len(board.null_move) != n:
        return 0
    h = board.hash_stack[-1]
    k = -1
    for i in range(n - 1, -1, -1):
        if board.hash_stack[i] == h:
            k = i
            break
    if k < 0:
        return 0
    span = n - k
    if span < 2 or span % 2:
        return 0
    us_all = True
    them_all = True
    for i in range(span):
        if board.null_move[k + i]:
            return 0
        gave = board.gave_check[k + i]
        if i % 2 == 0:
            if not gave:
                us_all = False
        elif not gave:
            them_all = False
    if us_all == them_all:
        return 0
    mag = perp_magnitude(ply)
    return -mag if us_all else mag


def move_repeats(board, move) -> bool:
    """走这一步后是否立刻回到已经出现过的局面。"""
    board.apply(move)
    try:
        return board.is_repetition()
    finally:
        board.undo()


def exchange_penalty(board, move, root_side=None) -> int:
    """我方主动兑车、马、炮且一层交换约打平时的罚分。

    子数 ≥24 为 60，≤12 为 0，中间按子数下降。对方吃子、被将军、
    白吃或明显占便宜都不扣。与原生核 exchange_penalty_of 同一公式。
    """
    from .constants import CANNON, CHARIOT, HORSE
    from .evaluate import see_value
    from .movegen import in_check

    if root_side is None:
        root_side = board.turn
    if board.turn != root_side or in_check(board, board.turn):
        return 0
    frm, to = move
    victim = board.cells[to]
    if not victim or (victim & 7) not in (HORSE, CHARIOT, CANNON):
        return 0
    see = see_value(board, (frm, to))
    if see < -30 or see > 80:
        return 0
    count = board.piece_count
    if count <= 12:
        return 0
    if count >= 24:
        return 60
    return 60 * (count - 12) // 12


try:
    from engine._xiangqi import bump_search_gen as _bump_search_gen
    from engine._xiangqi import current_search_gen as _current_search_gen
    from engine._xiangqi import search_cells as _native_search_cells
except ImportError:  # pragma: no cover - 未编译时 search() 报错
    _native_search_cells = None
    _bump_search_gen = None
    _current_search_gen = None

_search_lock = threading.Lock()
_accept_local = threading.local()
_PY_GEN = 0


class SearchCancelled(Exception):
    """有更新的局面接上了，这一轮搜索作废。"""


def cancel_running_search() -> int:
    """打断正在跑的搜索，返回新世代。新线程必须 bind 这个值。"""
    global _PY_GEN
    if _bump_search_gen is not None:
        return int(_bump_search_gen())
    _PY_GEN += 1
    return _PY_GEN


def current_search_token() -> int:
    if _current_search_gen is not None:
        return int(_current_search_gen())
    return _PY_GEN


def bind_search_token(token) -> None:
    """本线程只认这个世代；世代已变就不再搜索。"""
    _accept_local.token = token


def _bound_token():
    return getattr(_accept_local, "token", None)


def native_available() -> bool:
    """是否已加载 Cython 搜索核。"""
    return _native_search_cells is not None


def _outcome_from_native(raw) -> "SearchOutcome":
    return SearchOutcome(
        best_move=raw["best_move"],
        score=raw["score"],
        depth=raw["depth"],
        nodes=raw["nodes"],
        elapsed_ms=raw["elapsed_ms"],
        ranked=raw["ranked"],
        pv=raw["pv"],
        alt_depth=raw.get("alt_depth", 0),
        threads=int(raw.get("threads") or 1),
        stop=raw.get("stop") or "done",
        depth_ms=raw.get("depth_ms") or [],
    )


class SearchOutcome:
    """搜索结果容器。ranked 中每项为 (着法, 评分, 评分是否精确)。"""

    def __init__(self, best_move, score, depth, nodes, elapsed_ms, ranked, pv,
                 alt_depth=0, threads=1, stop="done", depth_ms=None):
        self.best_move = best_move
        self.score = score
        self.depth = depth
        self.nodes = nodes
        self.elapsed_ms = elapsed_ms
        self.ranked = ranked
        self.pv = pv
        self.alt_depth = alt_depth
        self.threads = threads
        self.stop = stop or "done"
        self.depth_ms = list(depth_ms or [])

    @property
    def mate_in(self):
        """若评分是杀棋，返回我方取胜所需步数，否则 None。"""
        if abs(self.score) > MATE - 1000:
            return (MATE - abs(self.score) + 1) // 2
        return None


def search(board, time_limit: float = 4.0, max_depth: int = 9,
           top_n: int = 2, fill_pv: bool = True) -> SearchOutcome:
    """迭代加深搜索入口。只调用 engine._xiangqi。

    time_limit 为总时间预算（秒）。根据上一层实际耗时预估下一层，
    超出预算就不再加深。
    top_n<=0 时跳过备选着法复核；fill_pv=False 时 PV 只跟置换表。
    """
    if _native_search_cells is None:
        raise RuntimeError(_NATIVE_MISSING)
    token = _bound_token()
    with _search_lock:
        if token is not None and token != current_search_token():
            raise SearchCancelled
        raw = _native_search_cells(
            board.cells, board.turn, time_limit, max_depth, top_n, fill_pv,
            -1 if token is None else int(token))
        if token is not None and token != current_search_token():
            raise SearchCancelled
        return _outcome_from_native(raw)

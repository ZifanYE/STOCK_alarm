"""
多因子打分策略：把几个经过因子体检的因子合成一个分数，每周买分数最高的一批。

    每个因子 → 每天截面去极值 + 标准化（z 分）→ 按权重加总 = 综合分
    每 rebalance 天调一次仓：买综合分最高的 top_n 只，等权
    缓冲：已持有的票只要还排在前 keep_rank 名就不卖，减少来回换手

权重两种来法（mode）：
  fixed  人工给定的带符号权重。符号来自研究期的因子体检（如低换手为负、低 PB 为正）。
  ridge  滚动岭回归：每天用「过去 window 天」里每只票的因子 z 分去回归它之后 h 天的
         相对收益（截面排名），得到当天的权重。只用 t 日之前已经实现的收益（s ≤ t-h-1），
         没有未来函数。权重的方向和大小都由数据决定，factors 里的数值只用来列出用哪些因子。
"""
import numpy as np
import pandas as pd

from ..factors import FACTORS, available, compute, standardize
from ..strategy import Context, Strategy


class MultiFactor(Strategy):
    name = "multifactor"
    title = "多因子打分"
    description = "多个因子 z 分加权合成，每周买综合分最高的一批，等权持有。"
    data_source = "research"      # 需要换手率、PB、PE，只有 universe.db 有
    defaults = {
        "factors": {"turn_20": -1.0, "vol_60": -1.0, "bp": 1.0, "ep": 1.0},
        "mode": "fixed",          # fixed | ridge
        "top_n": 25,
        "keep_rank": 40,          # 已持有的票排名还在这之内就继续拿
        "rebalance": 5,           # 每几个交易日调一次仓
        "weekly": False,          # True：改成每周第一个交易日收盘后调仓（忽略 rebalance）
        "max_per_industry": 0,    # 每个行业最多几只（0 = 不限）；防止全买成银行
        "h": 5,                   # ridge：回归的目标是之后 h 天的收益
        "window": 500,            # ridge：用过去多少个交易日的样本
        "min_window": 120,        # ridge：样本不足这么多天时不交易
        "lam": 0.1,               # ridge：收缩强度（相对 X'X 的平均对角线）
    }

    # ------------------------------------------------------------------ 准备
    def prepare(self, data) -> None:
        p = self.params
        keys = [k for k in p["factors"] if k in FACTORS]
        have = set(available(data))
        missing = [k for k in keys if k not in have]
        if missing:
            print(f"  ⚠️  {self.name}: 数据里缺 {missing} 需要的字段，这几个因子跳过")
        keys = [k for k in keys if k in have]
        if not keys:
            raise ValueError("没有可用的因子")
        self.keys = keys
        raw = compute(data, keys)
        z = {k: standardize(raw[k]) for k in keys}
        present = sum(z[k].notna().astype(int) for k in keys)
        X = np.stack([z[k].fillna(0.0).values for k in keys], axis=2)   # T × N × K

        if p["mode"] == "fixed":
            w = np.array([float(p["factors"][k]) for k in keys])
            W = np.tile(w, (len(data.dates), 1))
        elif p["mode"] == "ridge":
            W = self._ridge(data, X, present.values > 0)
        else:
            raise ValueError(f"mode 只能是 fixed / ridge，不是 {p['mode']}")

        score = np.einsum("tnk,tk->tn", X, W)
        ok = (present.values > 0) & np.isfinite(W).all(axis=1)[:, None]
        self.weights = pd.DataFrame(W, index=data.dates, columns=keys)
        self.score = pd.DataFrame(np.where(ok, score, np.nan), index=data.dates,
                                  columns=data.codes).where(data.universe & data.close.notna())

    def _ridge(self, data, X, has) -> np.ndarray:
        """逐日累加 X'X、X'y，再按窗口相减得到每一天可用的回归系数。"""
        from ..research import forward_excess
        p = self.params
        h, win = int(p["h"]), int(p["window"])
        y = forward_excess(data, h)
        yr = y.rank(axis=1, pct=True) - 0.5                 # 截面排名，抗极端值
        Y = yr.values
        T, N, K = X.shape
        valid = has & np.isfinite(Y)
        Xv = np.where(valid[:, :, None], X, 0.0)
        Yv = np.where(valid, Y, 0.0)
        xx = np.einsum("tnk,tnj->tkj", Xv, Xv)              # T × K × K
        xy = np.einsum("tnk,tn->tk", Xv, Yv)                # T × K
        cxx = np.concatenate([np.zeros((1, K, K)), np.cumsum(xx, axis=0)])
        cxy = np.concatenate([np.zeros((1, K)), np.cumsum(xy, axis=0)])
        W = np.full((T, K), np.nan)
        for i in range(T):
            hi = i - h                       # 只用 s ≤ i-h-1 的样本：cxx[hi] = 前 hi 行之和
            lo = max(0, hi - win)
            if hi - lo < p["min_window"]:
                continue
            A = cxx[hi] - cxx[lo]
            b = cxy[hi] - cxy[lo]
            lam = p["lam"] * np.trace(A) / K
            W[i] = np.linalg.solve(A + lam * np.eye(K), b)
        return W

    # ------------------------------------------------------------------ 每天
    def targets(self, ctx: Context) -> dict[str, float]:
        p, data, acct, d = self.params, ctx.data, ctx.account, ctx.date
        w = 1.0 / p["top_n"]
        held = list(acct.positions)
        if held and not self._is_rebalance_day(data, d):
            return {c: w for c in held}                     # 不是调仓日：拿着不动（空仓时立刻建仓）

        row = self.score.loc[d].dropna()
        if row.empty:
            return {c: w for c in held}
        rank = row.sort_index().sort_values(ascending=False, kind="stable")
        pos = pd.Series(np.arange(1, len(rank) + 1), index=rank.index)
        cap = p["max_per_industry"]
        count: dict[str, int] = {}

        def room(c):
            return not cap or count.get(data.industry.get(c, "未分类"), 0) < cap

        out = {}
        # 已持有的、排名还在 keep_rank 之内的先留下（按排名先后占行业名额）
        for c in sorted((c for c in held if c in pos.index and pos[c] <= p["keep_rank"]),
                        key=lambda c: pos[c]):
            if room(c):
                out[c] = w
                ind = data.industry.get(c, "未分类")
                count[ind] = count.get(ind, 0) + 1
        for c in rank.index:
            if len(out) >= p["top_n"]:
                break
            if c in out or not room(c):
                continue
            out[c] = w
            ind = data.industry.get(c, "未分类")
            count[ind] = count.get(ind, 0) + 1
        return out

    def _is_rebalance_day(self, data, d: str) -> bool:
        i = data.index_of(d)
        if not self.params["weekly"]:
            return i % self.params["rebalance"] == 0
        if i == 0:
            return True
        # 本周第一个交易日：和上一个交易日不在同一个自然周（只看过去，不需要知道明天是不是交易日）
        a, b = pd.Timestamp(data.dates[i - 1]), pd.Timestamp(d)
        return a.isocalendar()[:2] != b.isocalendar()[:2]

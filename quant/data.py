"""
行情数据层：把 market.db 读成「日期 × 代码」的宽表，供策略和撮合使用。

注意两点（都是回测结果偏乐观的来源，看结果时心里要有数）：
  1. 价格是**前复权**：收益率是对的，但早年的绝对价格偏低，按 100 股取整时略有误差。
  2. 股票池是**当前**的沪深300 成分股：被调出指数的票不在库里，存在幸存者偏差。
"""
import os
import sqlite3

import numpy as np
import pandas as pd

DB_PATH = os.path.join("data", "market.db")


def limit_pct(code: str) -> float:
    """涨跌停幅度：创业板(300/301)、科创板(688/689) 20%，其余 10%。ST 不在沪深300 里，不考虑。"""
    return 0.20 if code.startswith(("300", "301", "688", "689")) else 0.10


class MarketData:
    """
    open / high / low / close / volume：宽表，index = 日期字符串，columns = 代码。
    停牌日该格为 NaN（market.db 里停牌日本来就没有行）。
    """

    FIELDS = ["open", "high", "low", "close", "volume"]

    def __init__(self, bars: pd.DataFrame, meta: pd.DataFrame | None = None):
        bars = bars.sort_values(["date", "code"])
        for f in self.FIELDS:
            setattr(self, f, bars.pivot(index="date", columns="code", values=f))
        self.dates = list(self.close.index)
        self.codes = list(self.close.columns)

        # 停牌时沿用最后收盘价估值；涨跌停用「上一个有价交易日」的收盘
        self.close_ffill = self.close.ffill()
        self.prev_close = self.close_ffill.shift(1)
        lim = pd.Series({c: limit_pct(c) for c in self.codes})
        self.limit_up = self.prev_close * (1 + lim) * (1 - 1e-4)     # 留一点浮点余量
        self.limit_down = self.prev_close * (1 - lim) * (1 + 1e-4)

        meta = meta if meta is not None else pd.DataFrame(columns=["code", "name", "industry"])
        self.names = dict(zip(meta["code"], meta["name"]))
        self.industry = dict(zip(meta["code"], meta["industry"]))
        self._pos = {d: i for i, d in enumerate(self.dates)}

    # ------------------------------------------------------------------ 读取
    @classmethod
    def from_db(cls, path: str = DB_PATH, start: str | None = None) -> "MarketData":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到 {path}。本地先跑 python fetch_bs.py --full；"
                f"在 Actions 里它从 daily-signal 的缓存恢复。")
        conn = sqlite3.connect(path)
        try:
            q = "SELECT code,date,open,high,low,close,volume FROM daily"
            bars = pd.read_sql_query(q + (" WHERE date >= ?" if start else ""),
                                     conn, params=(start,) if start else ())
            meta = pd.read_sql_query(
                "SELECT code, name, COALESCE(industry,'未分类') AS industry "
                "FROM meta WHERE kind='stock'", conn)
        finally:
            conn.close()
        bars = bars[bars["code"].isin(set(meta["code"]))]   # 只要股票，不要 ETF
        if bars.empty:
            raise ValueError(f"{path} 里没有股票日线")
        return cls(bars, meta)

    # ------------------------------------------------------------------ 工具
    def index_of(self, date: str) -> int:
        return self._pos[date]

    def trading_days_between(self, d0: str, d1: str) -> int:
        """d0 → d1 隔了几个交易日（同一天为 0）。"""
        return self._pos[d1] - self._pos[d0]

    def stock(self, code: str) -> pd.DataFrame:
        """单只票的 OHLCV（去掉停牌日），列 date/open/high/low/close/volume —— 和 signals.py 的输入一致。"""
        df = pd.DataFrame({f: getattr(self, f)[code] for f in self.FIELDS})
        df = df.dropna(subset=["close"])
        return df.rename_axis("date").reset_index()

    def name(self, code: str) -> str:
        return self.names.get(code, code)

    def equal_weight_nav(self, start: str, end: str) -> pd.Series:
        """等权基准：股票池里每只票每天等权持有（停牌的当天收益记 0）。"""
        c = self.close_ffill.loc[start:end]
        ret = c.pct_change().replace([np.inf, -np.inf], np.nan)
        daily = ret.mean(axis=1, skipna=True).fillna(0.0)
        daily.iloc[0] = 0.0
        return (1 + daily).cumprod()

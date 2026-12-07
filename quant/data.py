"""
行情数据层：把 market.db 读成「日期 × 代码」的宽表，供策略和撮合使用。

两个数据源：
  market.db    当前沪深300 成分股（每日推送用）。股票池是「今天」的名单 → 有幸存者偏差。
               模拟盘用它（实盘本来就只能在今天的名单里选）。
  universe.db  fetch_universe.py 抓的「历史上进过沪深300 的全部股票」+ 每天的成分股名单。
               回测和因子研究用它：每天只在**当天**的成分股里打分选股，没有幸存者偏差。
               多了成交额、换手率、市盈率、市净率、ST 标记。

价格都是**前复权**：收益率是对的，但早年的绝对价格偏低，按 100 股取整时略有误差。
"""
import os
import sqlite3

import numpy as np
import pandas as pd

DB_PATH = os.path.join("data", "market.db")
UNIVERSE_PATH = os.path.join("data", "universe.db")
EXTRA = ["amount", "turn", "pe_ttm", "pb_mrq", "is_st"]     # 只有 universe.db 有


def limit_pct(code: str) -> float:
    """涨跌停幅度：创业板(300/301)、科创板(688/689) 20%，其余 10%。ST 不在沪深300 里，不考虑。"""
    return 0.20 if code.startswith(("300", "301", "688", "689")) else 0.10


class MarketData:
    """
    open / high / low / close / volume：宽表，index = 日期字符串，columns = 代码。
    停牌日该格为 NaN（market.db 里停牌日本来就没有行）。
    universe：同形状的布尔表，True = 当天是沪深300 成分股（且不是 ST）。
              market.db 没有历史名单，全部为 True。
    amount / turn / pe_ttm / pb_mrq / is_st：只有 universe.db 有，否则为 None。
    """

    FIELDS = ["open", "high", "low", "close", "volume"]

    def __init__(self, bars: pd.DataFrame, meta: pd.DataFrame | None = None,
                 members: pd.DataFrame | None = None, universe: pd.DataFrame | None = None,
                 source: str = ""):
        bars = bars.sort_values(["date", "code"])
        for f in self.FIELDS:
            setattr(self, f, bars.pivot(index="date", columns="code", values=f))
        self.dates = list(self.close.index)
        self.codes = list(self.close.columns)
        self.source = source
        for f in EXTRA:
            setattr(self, f, bars.pivot(index="date", columns="code", values=f)
                    .reindex_like(self.close) if f in bars else None)

        if universe is not None:
            self.universe = universe.reindex_like(self.close).fillna(False).astype(bool)
        elif members is not None and len(members):
            self.universe = _membership(members, self.close)
        else:
            self.universe = pd.DataFrame(True, index=self.close.index, columns=self.close.columns)
        if self.is_st is not None:
            self.universe &= ~(self.is_st.ffill().fillna(0) > 0)
        self.point_in_time = members is not None or universe is not None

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
    def research(cls, start: str | None = None) -> "MarketData":
        """回测/因子研究用：有 universe.db 就用它（无幸存者偏差），没有就退回 market.db。"""
        if os.path.exists(UNIVERSE_PATH):
            if universe_complete(UNIVERSE_PATH):
                return cls.from_universe(UNIVERSE_PATH, start)
            print("⚠️  data/universe.db 首次全量还没抓完，退回 market.db（当前成分股，有幸存者偏差）")
        else:
            print("⚠️  没有 data/universe.db，退回 market.db（当前成分股，有幸存者偏差）")
        return cls.from_db(DB_PATH, start)

    @classmethod
    def from_universe(cls, path: str = UNIVERSE_PATH, start: str | None = None) -> "MarketData":
        conn = sqlite3.connect(path)
        try:
            q = ("SELECT code,date,open,high,low,close,volume,amount,turn,pe_ttm,pb_mrq,is_st "
                 "FROM daily")
            bars = pd.read_sql_query(q + (" WHERE date >= ?" if start else ""),
                                     conn, params=(start,) if start else ())
            meta = pd.read_sql_query(
                "SELECT code, name, COALESCE(industry,'未分类') AS industry, back_factor "
                "FROM meta", conn)
            members = pd.read_sql_query("SELECT eff_date, code FROM members", conn)
        finally:
            conn.close()
        if bars.empty:
            raise ValueError(f"{path} 里没有日线")
        # 后复权 → 前复权：除以每只票最新的复权因子（最新一天 = 实际价格）
        f = meta.set_index("code")["back_factor"]
        missing = f.isna().sum()
        if missing:
            print(f"⚠️  {missing} 只没有复权因子，按后复权价使用（收益率不受影响）")
        factor = bars["code"].map(f).fillna(1.0)
        for c in ["open", "high", "low", "close"]:
            bars[c] = bars[c] / factor
        return cls(bars, meta, members=members, source="universe.db")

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
        return cls(bars, meta, source="market.db")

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
        """等权基准：每天等权持有前一天收盘时的成分股（停牌的当天收益记 0）。"""
        c = self.close_ffill.loc[start:end]
        ret = c.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        held = self.universe.shift(1).loc[start:end].fillna(False).astype(bool)
        ret = ret.where(held)
        daily = ret.mean(axis=1, skipna=True).fillna(0.0)
        daily.iloc[0] = 0.0
        return (1 + daily).cumprod()


def universe_complete(path: str = UNIVERSE_PATH) -> bool:
    """fetch_universe.py 把所有股票都抓过一遍后才记 complete=1；半成品库不拿来回测"""
    try:
        conn = sqlite3.connect(path)
        try:
            r = conn.execute("SELECT value FROM info WHERE key='complete'").fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return False
    return bool(r and r[0] == "1")


def _membership(members: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    """members(eff_date, code) → 日期 × 代码 的布尔表：每天用「生效日 ≤ 当天」的最新一版名单。"""
    versions = sorted(members["eff_date"].unique())
    sets = {v: set(members.loc[members["eff_date"] == v, "code"]) for v in versions}
    out = pd.DataFrame(False, index=like.index, columns=like.columns)
    vi = np.searchsorted(np.array(versions), np.array(like.index), side="right") - 1
    for k, v in enumerate(versions):
        rows = vi == k
        if rows.any():
            cols = [c for c in like.columns if c in sets[v]]
            out.loc[rows, cols] = True
    return out

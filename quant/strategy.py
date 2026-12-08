"""
策略基类。

一个策略只做一件事：**在某天收盘后，给出明天开盘时想持有的组合**（代码 → 目标权重）。
怎么成交、扣多少费用、涨停买不买得到，都交给 broker，策略不用管。

    class MyStrategy(Strategy):
        name = "my"
        title = "我的策略"
        defaults = {"n": 10}

        def prepare(self, data):           # 可选：一次性把指标算好（必须无未来函数）
            ...
        def targets(self, ctx) -> dict:    # 每天收盘后调用
            return {"600519": 0.1, ...}

回测和模拟盘调用的是同一个 targets()，所以模拟盘跑出来的就是回测验证过的逻辑。
"""
from dataclasses import dataclass

import pandas as pd

from .data import MarketData


@dataclass
class Context:
    date: str                 # 今天（已收盘）
    data: MarketData
    account: "object"         # broker.Account：positions / cash / equity


class Strategy:
    name = ""
    title = ""
    description = ""
    defaults: dict = {}
    # 模拟盘用哪份数据：live = market.db（当前成分股，每日推送同源）；
    # research = universe.db（要换手率、PE、PB 等字段的策略）
    data_source = "live"

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.name} 没有参数 {sorted(unknown)}，可用：{sorted(self.defaults)}")
        self.params = {**self.defaults, **params}

    def prepare(self, data: MarketData) -> None:
        """回测开始前调用一次。在这里预先算好指标，但每个值都只能用到当天为止的数据。"""

    def targets(self, ctx: Context) -> dict[str, float]:
        raise NotImplementedError


class SignalStrategy(Strategy):
    """
    「出信号就买，持有固定天数或止损就卖」的通用模板 —— 现有 MACD 类信号都套这个。

    子类只需实现 signal(df)：输入单只票的日线，输出每天的信号强度（0 = 没信号，越大越优先）。

    参数：
      max_positions  最多同时持有几只，每只占 1/max_positions 的资金
      hold_days      持有满几个交易日卖出
      stop_loss      收盘较买入价跌超这个比例就卖（0 表示不止损）
    """
    defaults = {"max_positions": 10, "hold_days": 10, "stop_loss": 0.08}

    def signal(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def prepare(self, data: MarketData) -> None:
        cols = {}
        for code in data.codes:
            df = data.stock(code)
            if len(df) < 60:
                continue
            s = self.signal(df)
            cols[code] = pd.Series(s.values, index=df["date"].values, dtype=float)
        # 上市不足 60 天的票没有信号列，补成 0，保证和行情宽表的列对齐
        self.scores = (pd.DataFrame(cols)
                       .reindex(index=data.dates, columns=data.codes).fillna(0.0))

    def targets(self, ctx: Context) -> dict[str, float]:
        p, data, acct, d = self.params, ctx.data, ctx.account, ctx.date
        close = data.close_ffill.loc[d]
        w = 1.0 / p["max_positions"]

        keep = {}
        for code, pos in acct.positions.items():
            held = data.trading_days_between(pos.entry_date, d)
            ret = close[code] / pos.entry_price - 1
            if held >= p["hold_days"]:
                continue
            if p["stop_loss"] and ret <= -p["stop_loss"]:
                continue
            keep[code] = w

        slots = p["max_positions"] - len(keep)
        if slots > 0 and d in self.scores.index:
            row = self.scores.loc[d]
            today = data.close.loc[d]
            member = data.universe.loc[d]                   # 只买当天的成分股
            cand = row[(row > 0) & today.notna() & member & ~row.index.isin(list(acct.positions))]
            # 强度高的优先；同分按代码排，保证结果可复现
            cand = cand.sort_index().sort_values(ascending=False, kind="stable")
            for code in cand.index[:slots]:
                keep[code] = w
        return keep

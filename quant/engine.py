"""
引擎：每个交易日做三件事，回测和模拟盘都只调用 run_day()。

    开盘  按昨天收盘算出的目标持仓成交（broker）
    收盘  按收盘价估值，记录净值
    收盘后 策略看今天为止的数据，给出明天的目标持仓
"""
from dataclasses import dataclass

import pandas as pd

from .broker import Account, SimBroker, Costs
from .data import MarketData
from .metrics import summarize
from .strategy import Context, Strategy


def run_day(strategy: Strategy, data: MarketData, broker: SimBroker,
            acct: Account, date: str, pending: dict | None) -> dict:
    """推进一天，返回明天开盘要执行的目标持仓。"""
    if pending is not None:
        broker.execute(acct, date, pending)
    acct.mark(date, data)
    return strategy.targets(Context(date, data, acct))


@dataclass
class BacktestResult:
    strategy: Strategy
    start: str
    end: str
    capital: float
    nav: pd.Series            # 策略净值，起点 1
    bench: pd.Series          # 等权基准净值，起点 1
    trades: pd.DataFrame
    account: Account

    @property
    def metrics(self) -> dict:
        return summarize(self.nav, self.bench, self.trades)


def backtest(strategy: Strategy, data: MarketData, start: str | None = None,
             end: str | None = None, capital: float = 1_000_000,
             costs: Costs | None = None, warmup: int = 120) -> BacktestResult:
    """
    warmup：开头留多少个交易日给指标「热身」（MACD、一年绿柱常态等），这段不交易。
    """
    dates = data.dates
    lo = max(warmup, 0)
    if start:
        lo = max(lo, next((i for i, d in enumerate(dates) if d >= start), len(dates)))
    hi = len(dates) - 1
    if end:
        hi = max(i for i, d in enumerate(dates) if d <= end)
    if lo > hi:
        raise ValueError("回测区间内没有交易日（或全被热身期占用）")
    days = dates[lo:hi + 1]

    strategy.prepare(data)
    broker = SimBroker(data, costs)
    acct = Account(cash=capital)
    pending = None
    for d in days:
        pending = run_day(strategy, data, broker, acct, d, pending)

    nav = pd.Series({h["date"]: h["equity"] / capital for h in acct.history})
    bench = data.equal_weight_nav(days[0], days[-1])
    return BacktestResult(strategy, days[0], days[-1], capital, nav, bench,
                          pd.DataFrame(acct.trades), acct)

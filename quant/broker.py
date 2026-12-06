"""
模拟券商：账户 + 按 A 股规则撮合。

成交规则（每天开盘执行前一天收盘后算出的目标持仓）：
  - 成交价 = 开盘价，再加不利滑点（买高一点、卖低一点）
  - 先卖后买，卖出回笼的钱当天就能用来买
  - 停牌（当天没有开盘价）：买卖都不成交，第二天策略会重新决定
  - 开盘即涨停买不进，开盘即跌停卖不出
  - T+1：当天买的当天不能卖（按「收盘决策、次日开盘成交」的节奏，天然满足，这里再兜底检查）
  - 买入按 100 股一手向下取整；钱不够就少买，一手都买不起就放弃
  - 已持有的票不做再平衡，只处理「新买入」和「清仓卖出」，避免来回小额调仓
"""
import math
from dataclasses import dataclass, field, asdict

from .data import MarketData


@dataclass
class Costs:
    commission: float = 0.00025      # 佣金 万2.5，双向
    min_commission: float = 5.0      # 单笔最低 5 元
    stamp_tax: float = 0.0005        # 印花税 0.05%，仅卖出
    transfer_fee: float = 0.00001    # 过户费 0.001%，双向
    slippage: float = 0.001          # 滑点 0.1%

    def fees(self, amount: float, sell: bool) -> float:
        f = max(amount * self.commission, self.min_commission) + amount * self.transfer_fee
        return f + (amount * self.stamp_tax if sell else 0.0)


@dataclass
class Position:
    code: str
    shares: int
    entry_date: str
    entry_price: float        # 成交价（含滑点）
    cost: float               # 买入总花费（含费用）


@dataclass
class Account:
    cash: float
    positions: dict = field(default_factory=dict)       # code -> Position
    trades: list = field(default_factory=list)          # 每笔成交一个 dict
    history: list = field(default_factory=list)         # 每天收盘一个 dict
    equity: float = 0.0                                  # 最近一次收盘的总资产

    def __post_init__(self):
        if not self.equity:
            self.equity = self.cash

    def mark(self, date: str, data: MarketData) -> None:
        """收盘估值。停牌的票用最后一个收盘价。"""
        close = data.close_ffill.loc[date]
        value = sum(p.shares * float(close[c]) for c, p in self.positions.items())
        self.equity = self.cash + value
        self.history.append({"date": date, "cash": round(self.cash, 2),
                             "equity": round(self.equity, 2), "positions": len(self.positions)})

    # 模拟盘要把账户存成 JSON
    def to_dict(self) -> dict:
        return {"cash": self.cash, "equity": self.equity,
                "positions": {c: asdict(p) for c, p in self.positions.items()},
                "trades": self.trades, "history": self.history}

    @classmethod
    def from_dict(cls, d: dict) -> "Account":
        a = cls(cash=d["cash"], trades=d.get("trades", []), history=d.get("history", []),
                equity=d.get("equity", d["cash"]))
        a.positions = {c: Position(**p) for c, p in d.get("positions", {}).items()}
        return a


class SimBroker:
    def __init__(self, data: MarketData, costs: Costs | None = None, lot: int = 100):
        self.data = data
        self.costs = costs or Costs()
        self.lot = lot

    def execute(self, acct: Account, date: str, targets: dict[str, float]) -> list[dict]:
        """在 date 开盘按目标持仓调仓。权重 × 前一天收盘的总资产 = 每只新票的目标金额。"""
        d, c = self.data, self.costs
        opn, up, down = d.open.loc[date], d.limit_up.loc[date], d.limit_down.loc[date]
        budget_base = acct.equity
        fills = []

        # ---- 卖：持有但不在目标里的
        for code in sorted(set(acct.positions) - set(targets)):
            pos = acct.positions[code]
            o = opn.get(code)
            if o is None or math.isnan(o):
                continue                                    # 停牌
            if pos.entry_date >= date:
                continue                                    # T+1
            if o <= down.get(code, 0):
                continue                                    # 跌停卖不出
            price = o * (1 - c.slippage)
            amount = pos.shares * price
            fee = c.fees(amount, sell=True)
            acct.cash += amount - fee
            pnl = amount - fee - pos.cost
            del acct.positions[code]
            fills.append({"date": date, "side": "sell", "code": code, "name": d.name(code),
                          "shares": pos.shares, "price": round(price, 4), "fee": round(fee, 2),
                          "entry_date": pos.entry_date, "pnl": round(pnl, 2),
                          "ret": round(pnl / pos.cost, 6),
                          "hold_days": d.trading_days_between(pos.entry_date, date)})

        # ---- 买：目标里有、还没持有的（按权重从大到小，同权按代码）
        buys = sorted(set(targets) - set(acct.positions), key=lambda k: (-targets[k], k))
        for code in buys:
            o = opn.get(code)
            if o is None or math.isnan(o):
                continue                                    # 停牌
            if o >= up.get(code, math.inf):
                continue                                    # 涨停买不进
            price = o * (1 + c.slippage)
            want = targets[code] * budget_base
            shares = int(min(want, acct.cash) // (price * self.lot)) * self.lot
            while shares > 0 and shares * price + c.fees(shares * price, False) > acct.cash:
                shares -= self.lot
            if shares <= 0:
                continue
            amount = shares * price
            fee = c.fees(amount, sell=False)
            acct.cash -= amount + fee
            acct.positions[code] = Position(code, shares, date, price, amount + fee)
            fills.append({"date": date, "side": "buy", "code": code, "name": d.name(code),
                          "shares": shares, "price": round(price, 4), "fee": round(fee, 2)})

        acct.trades.extend(fills)
        return fills

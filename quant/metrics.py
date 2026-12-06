"""绩效指标。一年按 244 个交易日算。"""
import numpy as np
import pandas as pd

DAYS_PER_YEAR = 244


def max_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min()) if len(nav) else 0.0


def summarize(nav: pd.Series, bench: pd.Series | None = None,
              trades: pd.DataFrame | None = None) -> dict:
    n = len(nav)
    if n < 2:
        return {}
    total = float(nav.iloc[-1] / nav.iloc[0] - 1)
    years = (n - 1) / DAYS_PER_YEAR
    ret = nav.pct_change().dropna()
    vol = float(ret.std() * np.sqrt(DAYS_PER_YEAR))
    ann = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else None
    m = {
        "total_return": total,
        "annual_return": ann,
        "annual_vol": vol,
        "sharpe": float(ret.mean() / ret.std() * np.sqrt(DAYS_PER_YEAR)) if ret.std() > 0 else None,
        "max_drawdown": max_drawdown(nav),
        "days": n,
    }
    if bench is not None and len(bench):
        b = bench.reindex(nav.index).ffill()
        m["bench_return"] = float(b.iloc[-1] / b.iloc[0] - 1)
        m["excess_return"] = total - m["bench_return"]
        m["bench_max_drawdown"] = max_drawdown(b)
    if trades is not None and len(trades) and "side" in trades:
        sells = trades[trades["side"] == "sell"]
        m["trades"] = int(len(sells))
        if len(sells):
            m["win_rate"] = float((sells["ret"] > 0).mean())
            m["avg_trade_return"] = float(sells["ret"].mean())
            m["avg_hold_days"] = float(sells["hold_days"].mean())
        m["fees"] = float(trades["fee"].sum())
    return m

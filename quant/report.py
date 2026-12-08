"""
导出给 Astock 网站的 JSON（reports/platform/）：
  summary.json   各策略回测指标 + 模拟盘现状，一张对比表
  backtest.json  各策略回测净值曲线（含等权基准）+ 最近成交
  paper.json     各模拟盘的净值、持仓、最近成交、明日目标
"""
import datetime
import json
import os

from .data import MarketData
from .engine import backtest
from .paper import load_state
from .strategies import ACTIVE, build

OUT_DIR = os.path.join("reports", "platform")
SCHEMA_VERSION = 1
NOTE_BIASED = "回测股票池为当前沪深300 成分股，存在幸存者偏差，结果偏乐观。"
NOTE_PIT = "回测每天只在当天的沪深300 成分股里选股（历史成分股，无幸存者偏差），剔除 ST。"
NOTES = [
    "价格为前复权；按次日开盘价成交，含佣金万2.5（最低5元）、印花税0.05%、滑点0.1%。",
    "基准为股票池等权持有。",
]


def _r(v, n=6):
    return round(v, n) if isinstance(v, float) else v


def export(data: MarketData, out_dir: str = OUT_DIR, start: str | None = None,
           recent_trades: int = 100, live: MarketData | None = None) -> dict:
    """data：回测用（优先 universe.db）；live：模拟盘估值用（market.db），不给就用 data。"""
    live = live or data
    os.makedirs(out_dir, exist_ok=True)
    tz = datetime.timezone(datetime.timedelta(hours=8))
    generated = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M")

    summary = {"schema_version": SCHEMA_VERSION, "generated_at": generated,
               "data_as_of": data.dates[-1], "universe": int(data.universe.iloc[-1].sum()),
               "notes": [NOTE_PIT if data.point_in_time else NOTE_BIASED] + NOTES,
               "backtest_source": data.source, "strategies": []}
    bt_out = {"dates": None, "bench": None, "strategies": {}}
    paper_out = {}

    for key in ACTIVE:
        s = build(key)
        res = backtest(s, data, start=start)
        m = {k: _r(v) for k, v in res.metrics.items()}
        print(f"  回测 {key:<14} 总收益 {m['total_return']:+.1%}　超额 {m.get('excess_return', 0):+.1%}"
              f"　回撤 {m['max_drawdown']:.1%}　交易 {m.get('trades', 0)} 笔")
        if bt_out["dates"] is None:
            bt_out["dates"] = list(res.nav.index)
            bt_out["bench"] = [_r(float(v)) for v in res.bench.reindex(res.nav.index).ffill()]
        trades = res.trades.tail(recent_trades).to_dict("records") if len(res.trades) else []
        bt_out["strategies"][key] = {"nav": [_r(float(v)) for v in res.nav],
                                     "trades": trades}

        entry = {"key": key, "name": s.name, "title": s.title, "description": s.description,
                 "params": s.params, "backtest": {"start": res.start, "end": res.end, **m}}

        st = load_state(key)
        if st:
            acct = st["account"]
            src = data if s.data_source == "research" and data.point_in_time else live
            close = src.close_ffill.iloc[-1]
            positions = []
            for code, p in acct["positions"].items():
                last = float(close.get(code, p["entry_price"]))
                positions.append({"code": code, "name": src.name(code), "shares": p["shares"],
                                  "entry_date": p["entry_date"], "entry_price": p["entry_price"],
                                  "last": round(last, 3),
                                  "ret": _r(last / p["entry_price"] - 1),
                                  "value": round(p["shares"] * last, 2)})
            paper_out[key] = {
                "title": s.title, "start_date": st["start_date"], "last_date": st["last_date"],
                "capital": st["capital"], "equity": acct["equity"], "cash": acct["cash"],
                "history": acct["history"], "positions": positions,
                "trades": acct["trades"][-recent_trades:],
                "pending": [{"code": c, "name": src.name(c), "weight": w}
                            for c, w in sorted((st["pending"] or {}).items())],
            }
            entry["paper"] = {"start_date": st["start_date"], "last_date": st["last_date"],
                              "equity": acct["equity"],
                              "return": _r(acct["equity"] / st["capital"] - 1),
                              "positions": len(positions)}
        summary["strategies"].append(entry)

    for name, obj in (("summary", summary), ("backtest", bt_out), ("paper", paper_out)):
        with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=str)
    print(f"  📝 已导出 → {out_dir}/")
    return summary

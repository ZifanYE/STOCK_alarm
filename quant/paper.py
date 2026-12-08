"""
模拟盘：每个策略一个虚拟账户，状态存在 data/paper/<key>.json（随仓库提交，可追溯）。

每天收盘后跑一次 python -m quant paper：
  - 新策略：从今天开始，今天只生成明天的目标持仓，不成交
  - 老策略：把上次处理之后的每个交易日依次用 run_day() 推进（漏跑几天也能补上）
和回测走的是同一个 run_day()，所以模拟盘的表现可以直接和回测对照。
"""
import json
import os

from .broker import Account, SimBroker
from .data import MarketData
from .engine import run_day
from .strategies import ACTIVE, build

PAPER_DIR = os.path.join("data", "paper")


def state_path(key: str) -> str:
    return os.path.join(PAPER_DIR, f"{key}.json")


def load_state(key: str) -> dict | None:
    p = state_path(key)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_state(key: str, state: dict) -> None:
    os.makedirs(PAPER_DIR, exist_ok=True)
    with open(state_path(key), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)


def step_one(key: str, data: MarketData, capital: float = 1_000_000) -> dict:
    strat = build(key)
    state = load_state(key)
    if state is None:
        state = {"key": key, "strategy": strat.name, "title": strat.title,
                 "params": strat.params, "capital": capital,
                 "start_date": None, "last_date": None, "pending": None,
                 "account": Account(cash=capital).to_dict()}
        todo = data.dates[-1:]                      # 新开户：只从最新一天开始
    else:
        if state["params"] != strat.params:
            print(f"  ⚠️  {key} 参数变了：{state['params']} → {strat.params}"
                  f"（账户延续，之后按新参数交易）")
            state["params"] = strat.params
        todo = [d for d in data.dates if d > state["last_date"]]

    if not todo:
        print(f"  {key}: 已是最新（{state['last_date']}）")
        return state

    strat.prepare(data)
    broker = SimBroker(data)
    acct = Account.from_dict(state["account"])
    pending = state["pending"]
    for d in todo:
        pending = run_day(strat, data, broker, acct, d, pending)

    state.update({"account": acct.to_dict(), "pending": pending, "last_date": todo[-1],
                  "start_date": state["start_date"] or todo[0]})
    save_state(key, state)
    ret = acct.equity / state["capital"] - 1
    print(f"  {key}: 推进 {len(todo)} 天 → {todo[-1]}　总资产 {acct.equity:,.0f}"
          f"（{ret:+.2%}）　持仓 {len(acct.positions)} 只　明日目标 {len(pending)} 只")
    return state


def run(data: MarketData, keys: list[str] | None = None,
        research: MarketData | None = None) -> dict:
    """data：market.db；research：universe.db，给 data_source="research" 的策略用（没有就跳过它们）。"""
    out = {}
    for k in keys or list(ACTIVE):
        if build(k).data_source == "research":
            if research is None or not research.point_in_time:
                print(f"  {k}: 需要 universe.db，暂时跳过")
                continue
            out[k] = step_one(k, research)
        else:
            out[k] = step_one(k, data)
    return out

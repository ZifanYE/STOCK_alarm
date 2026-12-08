"""
多因子组合对比：python -m quant combo

把几套候选组合（因子 + 权重方式）放在一起比，只看研究期和验证期，测试期（2025 年起）锁住：
  - 综合分的 IC（研究期 / 验证期）
  - 真实回测：每周买综合分前 top_n 只，含全部交易成本，分研究期、验证期两段各跑一次
  - ridge 模式在验证期最后一天学到的权重（看看数据认为哪个因子重要）

候选里的符号来自研究期的因子体检（12-08 那次）：低换手/低振幅/低波动为负，低 PB/PE 为正。
"""
import numpy as np
import pandas as pd

from .data import MarketData
from .engine import backtest
from .research import MAIN_H, PERIODS, _ic_stats, forward_excess, period_dates, rank_ic
from .strategies.multifactor import MultiFactor

LOW_ACT = {"turn_20": -1.0, "range_20": -1.0, "vol_20": -1.0, "vol_60": -1.0}
VALUE = {"bp": 1.0, "ep": 1.0}

CANDIDATES = {
    "value": ("只用估值", {"factors": VALUE}),
    "lowact": ("只用低活跃/低波动", {"factors": LOW_ACT}),
    "lean": ("精简：低换手+低波动+估值", {"factors": {"turn_20": -1.0, "vol_60": -1.0, **VALUE}}),
    "balanced": ("两类各占一半", {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE}),
    # 精选：集中持股、每周一次、每个行业最多 2 只
    "select10": ("精选 10 只，行业最多 2 只，每周调仓",
                 {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                  "top_n": 10, "keep_rank": 20, "weekly": True, "max_per_industry": 2}),
    "select3": ("精选 3 只，每个行业 1 只，排名掉出前 6 才卖",
                {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                 "top_n": 3, "keep_rank": 6, "weekly": True, "max_per_industry": 1}),
    "select3_k10": ("精选 3 只，每个行业 1 只，排名掉出前 10 才卖（换手更低）",
                    {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                     "top_n": 3, "keep_rank": 10, "weekly": True, "max_per_industry": 1}),
    "select3_nocap": ("精选 3 只，不限行业（对照）",
                      {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                       "top_n": 3, "keep_rank": 6, "weekly": True}),
    "select10_nocap": ("精选 10 只，不限行业（对照）",
                       {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                        "top_n": 10, "keep_rank": 20, "weekly": True}),
    "select15": ("精选 15 只，行业最多 2 只，每周调仓",
                 {"factors": {k: v / 2 for k, v in LOW_ACT.items()} | VALUE,
                  "top_n": 15, "keep_rank": 30, "weekly": True, "max_per_industry": 2}),
    "ridge6": ("同 6 个因子，滚动回归定权重",
               {"factors": {**LOW_ACT, **VALUE}, "mode": "ridge"}),
    "ridge_all": ("全部因子丢进回归（对照：会不会过拟合）", {"factors": "ALL", "mode": "ridge"}),
}


def _params(spec: dict, data: MarketData) -> dict:
    p = dict(spec)
    if p.get("factors") == "ALL":
        from .factors import available
        p["factors"] = {k: 1.0 for k in available(data)}
    return p


def _period_range(period: str) -> tuple[str | None, str | None]:
    return PERIODS[period]


def evaluate(data: MarketData, keys=None, top_n: int = 25, unlock_test: bool = False) -> list[dict]:
    keys = keys or list(CANDIDATES)
    y = forward_excess(data, MAIN_H)
    out = []
    for k in keys:
        title, spec = CANDIDATES[k]
        p = {"top_n": top_n} | _params(spec, data)     # 候选自己写了 top_n 就用自己的
        s = MultiFactor(**p)
        s.prepare(data)
        ic = rank_ic(s.score, y)
        rec = {"key": k, "title": title, "factors": s.keys, "mode": p.get("mode", "fixed"),
               "ic": {}, "bt": {}}
        for per in ("research", "validate") + (("test",) if unlock_test else ()):
            rec["ic"][per] = _ic_stats(ic.reindex(period_dates(data.dates, per, MAIN_H, True))
                                       .dropna(), MAIN_H)
            lo, hi = _period_range(per)
            strat = MultiFactor(**p)
            res = backtest(strat, data, start=lo, end=hi)
            m = res.metrics
            years = max(m["days"] - 1, 1) / 244
            m["bench_annual"] = (1 + m["bench_return"]) ** (1 / years) - 1
            m["excess_annual"] = (m["annual_return"] or 0) - m["bench_annual"]
            m["start"], m["end"] = res.start, res.end
            rec["bt"][per] = m
        if rec["mode"] == "ridge":
            last = period_dates(data.dates, "validate", MAIN_H, False)[-1]
            rec["last_weights"] = s.weights.loc[last].round(4).to_dict()
        out.append(rec)
    return out


def text_report(rows: list[dict]) -> str:
    def pc(v):
        return "   —  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+6.1%}"

    lines = ["多因子组合对比（只看研究期 / 验证期，测试期锁住）",
             "IC = 综合分的日均 5 日 Rank IC；回测 = 每周买综合分前 N 只等权（默认 25，精选组合见说明），含全部交易成本；超额 = 年化收益 − 等权基准年化",
             "",
             f"  {'组合':<10} {'研究IC':>7} {'t':>5} {'验证IC':>7} │ {'研究年化':>7} {'超额':>7} {'回撤':>7} {'夏普':>5} │"
             f" {'验证年化':>7} {'超额':>7} {'回撤':>7} {'夏普':>5} {'交易':>5}  说明"]
    for r in rows:
        ir, iv = r["ic"]["research"] or {}, r["ic"]["validate"] or {}
        br, bv = r["bt"]["research"], r["bt"]["validate"]
        lines.append(
            f"  {r['key']:<10} {ir.get('mean', np.nan):>+7.3f} {ir.get('t') or 0:>+5.1f} "
            f"{iv.get('mean', np.nan):>+7.3f} │ {pc(br['annual_return'])}  {pc(br['excess_annual'])} "
            f"{pc(br['max_drawdown'])} {br['sharpe'] or 0:>5.2f} │ {pc(bv['annual_return'])}  "
            f"{pc(bv['excess_annual'])} {pc(bv['max_drawdown'])} {bv['sharpe'] or 0:>5.2f} "
            f"{bv.get('trades', 0):>5}  {r['title']}")
    b = rows[0]["bt"]
    lines += ["", f"  等权基准年化：研究期 {pc(b['research']['bench_annual'])}"
                  f"（{b['research']['start']} ~ {b['research']['end']}）　"
                  f"验证期 {pc(b['validate']['bench_annual'])}"
                  f"（{b['validate']['start']} ~ {b['validate']['end']}）"]
    for r in rows:
        if "test" in r["bt"]:
            t, it = r["bt"]["test"], r["ic"]["test"] or {}
            lines.append(f"  🔓 测试期 {r['key']}（{t['start']} ~ {t['end']}）：IC {it.get('mean', np.nan):+.3f}"
                         f"　年化 {pc(t['annual_return'])}　基准 {pc(t['bench_annual'])}"
                         f"　超额 {pc(t['excess_annual'])}　回撤 {pc(t['max_drawdown'])}"
                         f"　夏普 {t['sharpe'] or 0:.2f}　交易 {t.get('trades', 0)}")
    for r in rows:
        if r.get("last_weights"):
            ws = sorted(r["last_weights"].items(), key=lambda kv: -abs(kv[1]))
            lines.append(f"  {r['key']} 验证期末的回归权重：" +
                         "  ".join(f"{k} {v:+.3f}" for k, v in ws[:12]))
    return "\n".join(lines)


def check(data: MarketData, keys=None, samples: int = 3, seed: int = 0) -> list[str]:
    """
    未来函数检查：在几个历史日期 t 上，用完整数据和只截到 t 的数据各算一遍，
    t 日的综合分和回归权重必须一模一样。
    """
    from .check import truncate
    rng = np.random.default_rng(seed)
    cand = data.dates[300:-1]
    dates = sorted(rng.choice(cand, size=min(samples, len(cand)), replace=False))
    bad = []
    for k in keys or list(CANDIDATES):
        spec = _params(CANDIDATES[k][1], data)
        full = MultiFactor(**spec)
        full.prepare(data)
        ok_all = True
        for d in dates:
            t = MultiFactor(**spec)
            t.prepare(truncate(data, d))
            a = full.score.loc[d]
            b = t.score.loc[d].reindex(a.index)    # 截断数据里没有 t 之后才上市的票
            wa, wb = full.weights.loc[d].values, t.weights.loc[d].values
            ok = (a.isna().equals(b.isna()) and np.allclose(a.fillna(0), b.fillna(0), atol=1e-9)
                  and np.allclose(np.nan_to_num(wa), np.nan_to_num(wb), atol=1e-9))
            ok_all &= ok
        print(f"  {k:<10} {'✅' if ok_all else '❌'}（{', '.join(dates)}）")
        if not ok_all:
            bad.append(k)
    return bad

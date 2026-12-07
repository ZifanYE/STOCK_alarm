"""
因子体检：python -m quant factors

对每个因子回答「今天打分高的票，之后是不是真的涨得多」：

  IC        每天把 300 只票按因子排名、按未来收益排名，两个排名的相关系数。
            > 0 说明分高的涨得多（动量），< 0 说明分低的涨得多（反转）。
            日均 |IC| 到 0.03 就算有用，0.05 以上算强。
  ICIR      IC 均值 / IC 标准差，衡量稳不稳。|ICIR| > 0.3 比较可靠。
  t 值      用不重叠的样本算的显著性，|t| > 2 才不太像运气。
  五分组     按因子把票分 5 组、每 h 天换一次，看每组相对全市场的年化超额。
            A 股不好做空，所以最关心「最好那一组」扣掉换手成本后还剩多少。

未来收益按「t 日收盘出分 → t+1 开盘买（开盘涨停买不到的剔除）→ 持有 h 天后开盘卖」计算，
再减去同一天全部可买股票的平均（即相对收益），去掉大盘涨跌的影响。

时间按三段切开，防止自己骗自己：
  研究期  ~ 2023 年底    用来挑因子、定组合
  验证期  2024 年        看研究期的结论还成不成立
  测试期  2025 年起      默认锁住不看，最后定稿时才打开一次（--unlock-test）
每段末尾留出 h 天空档，避免持有期跨进下一段。
"""
import datetime

import numpy as np
import pandas as pd

from .data import MarketData
from .factors import FACTORS, available, compute

HORIZONS = [1, 5, 10, 20]
MAIN_H = 5                    # 主要看的持有期（和每周调仓对齐）
ROUND_TRIP_COST = 0.003       # 一买一卖：佣金+印花税+过户费+两次滑点 ≈ 0.3%
MIN_STOCKS = 30
PERIODS = {
    "research": (None, "2023-12-31"),
    "validate": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", None),
}
PERIOD_NAMES = {"research": "研究期", "validate": "验证期", "test": "测试期"}


# ---------------------------------------------------------------- 未来收益
def forward_excess(d: MarketData, h: int) -> pd.DataFrame:
    """t 行 = t+1 开盘买、t+1+h 开盘卖的收益减去当天截面均值。买不到的为 NaN。"""
    entry = d.open.shift(-1)
    can_buy = entry.notna() & (entry < d.limit_up.shift(-1)) & d.universe   # t 日的成分股
    exit_ = d.open.ffill().shift(-(h + 1))
    fwd = (exit_ / entry - 1).where(can_buy)
    return fwd.sub(fwd.mean(axis=1), axis=0)


# ---------------------------------------------------------------- 统计工具
def rank_ic(f: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    """逐日 Spearman 相关。"""
    m = f.notna() & y.notna()
    fr = f.where(m).rank(axis=1)
    yr = y.where(m).rank(axis=1)
    fr = fr.sub(fr.mean(axis=1), axis=0)
    yr = yr.sub(yr.mean(axis=1), axis=0)
    num = (fr * yr).sum(axis=1)
    den = np.sqrt((fr ** 2).sum(axis=1) * (yr ** 2).sum(axis=1))
    ic = num / den
    return ic[m.sum(axis=1) >= MIN_STOCKS].dropna()


def period_dates(dates: list, period: str, h: int, unlock: bool) -> list:
    if period == "test" and not unlock:
        return []
    s, e = PERIODS[period]
    idx = [i for i, t in enumerate(dates) if (s is None or t >= s) and (e is None or t <= e)]
    if not idx:
        return []
    last = idx[-1] - (h + 1) if e is not None else len(dates) - 1 - (h + 1)
    return [dates[i] for i in idx if i <= last]


def _ic_stats(ic: pd.Series, h: int) -> dict | None:
    if len(ic) < 20:
        return None
    nonover = ic.iloc[::h]
    t = nonover.mean() / (nonover.std() / np.sqrt(len(nonover))) if len(nonover) > 2 else None
    return {"mean": ic.mean(), "ir": ic.mean() / ic.std() if ic.std() else None,
            "t": t, "pos_rate": float((ic > 0).mean()), "n": int(len(ic))}


def quintiles(f: pd.DataFrame, y: pd.DataFrame, dates: list, h: int, sign: float,
              groups: int = 5) -> dict | None:
    """每 h 天调仓一次的五分组。sign>0 时第 5 组是「最好那组」，<0 时第 1 组是。"""
    sample = dates[::h]
    rets, members, prev = [], [], None
    for t in sample:
        fv, yv = f.loc[t], y.loc[t]
        ok = fv.notna() & yv.notna()
        if ok.sum() < MIN_STOCKS or fv[ok].nunique() < groups:
            continue
        pct = fv[ok].rank(pct=True)
        g = np.ceil(pct * groups).clip(1, groups).astype(int)
        rets.append(yv[ok].groupby(g).mean().reindex(range(1, groups + 1)).values)
        best = set(g[g == (groups if sign > 0 else 1)].index)
        members.append(best)
    if len(rets) < 6:
        return None
    r = pd.DataFrame(rets, columns=range(1, groups + 1)).fillna(0.0)
    per_year = 244 / h

    def ann(x):
        return float((1 + x).prod() ** (per_year / len(x)) - 1)

    turnover = [1 - len(a & b) / max(len(b), 1) for a, b in zip(members, members[1:])]
    to = float(np.mean(turnover)) if turnover else 0.0
    best_col = groups if sign > 0 else 1
    best = r[best_col]
    net = best - to * ROUND_TRIP_COST
    means = r.mean().values
    mono = float(pd.Series(means).rank().corr(pd.Series(range(1, groups + 1)), method="pearson"))
    return {
        "groups": [ann(r[c]) for c in r.columns],
        "long_short": ann(r[groups] - r[1]) * (1 if sign > 0 else -1),
        "best_group": best_col,
        "best": ann(best),
        "best_net": ann(net),
        "turnover": to,
        "monotonic": mono * (1 if sign > 0 else -1),
        "win_rate": float((best > 0).mean()),
        "rebalances": len(r),
    }


# ---------------------------------------------------------------- 主流程
def run(d: MarketData, keys=None, unlock_test: bool = False) -> dict:
    keys = keys or available(d)
    facs = compute(d, keys)
    fwd = {h: forward_excess(d, h) for h in HORIZONS}
    ics = {k: {h: rank_ic(facs[k], fwd[h]) for h in HORIZONS} for k in keys}
    periods = [p for p in PERIODS if p != "test" or unlock_test]

    out = []
    for k in keys:
        meta = FACTORS[k]
        rec = {"key": k, "title": meta["title"], "group": meta["group"], "desc": meta["desc"],
               "ic": {}, "quintile": {}, "yearly": {}, "monthly": {}}
        for h in HORIZONS:
            rec["ic"][h] = {}
            for p in periods:
                ds = period_dates(d.dates, p, h, unlock_test)
                rec["ic"][h][p] = _ic_stats(ics[k][h].reindex(ds).dropna(), h)
        # 方向以研究期为准，验证期只用来检验，不能反过来挑方向
        base = rec["ic"][MAIN_H]["research"]
        sign = 1.0 if (base and base["mean"] >= 0) else -1.0
        rec["sign"] = sign
        for p in periods:
            rec["quintile"][p] = quintiles(facs[k], fwd[MAIN_H],
                                           period_dates(d.dates, p, MAIN_H, unlock_test),
                                           MAIN_H, sign)
        visible = sum((period_dates(d.dates, p, MAIN_H, unlock_test) for p in periods), [])
        ic5 = ics[k][MAIN_H].reindex(visible).dropna()
        if len(ic5):
            idx = pd.to_datetime(ic5.index)
            rec["yearly"] = {str(y): float(v) for y, v in ic5.groupby(idx.year).mean().items()}
            rec["monthly"] = {m.strftime("%Y-%m"): float(v)
                              for m, v in ic5.groupby(idx.to_period("M")).mean().items()}
        out.append(rec)

    tz = datetime.timezone(datetime.timedelta(hours=8))
    return {
        "generated_at": datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M"),
        "data_as_of": d.dates[-1],
        "universe": int(d.universe.iloc[-1].sum()),
        "codes_total": len(d.codes),
        "source": d.source,
        "point_in_time": bool(d.point_in_time),
        "main_horizon": MAIN_H,
        "horizons": HORIZONS,
        "round_trip_cost": ROUND_TRIP_COST,
        "periods": {p: {"name": PERIOD_NAMES[p],
                        "start": (period_dates(d.dates, p, MAIN_H, True) or [None])[0],
                        "end": (period_dates(d.dates, p, MAIN_H, True) or [None])[-1],
                        "locked": p == "test" and not unlock_test}
                    for p in PERIODS},
        "factors": out,
        "corr": correlation(facs, period_dates(d.dates, "research", MAIN_H, unlock_test)),
    }


def correlation(facs: dict, dates: list, step: int = 5) -> dict:
    """研究期里，各因子截面排名的平均相关系数。高度相关的两个因子组合时只算一个。"""
    keys = list(facs)
    acc, n = np.zeros((len(keys), len(keys))), 0
    for t in dates[::step]:
        m = pd.DataFrame({k: facs[k].loc[t] for k in keys}).dropna()
        if len(m) < MIN_STOCKS:
            continue
        c = m.rank().corr().values
        if np.isnan(c).any():
            continue
        acc += c; n += 1
    mat = (acc / n).round(3).tolist() if n else None
    return {"keys": keys, "matrix": mat}


# ---------------------------------------------------------------- 未来函数检查
def check_lookahead(d: MarketData, samples: int = 4, seed: int = 0) -> list[str]:
    """截断数据算出来的 t 日因子值必须和完整数据一致。返回有问题的因子。"""
    from .check import truncate
    full = compute(d)
    rng = np.random.default_rng(seed)
    dates = sorted(rng.choice(d.dates[260:-1], size=min(samples, len(d.dates) - 261),
                              replace=False))
    bad = set()
    for t in dates:
        part = compute(truncate(d, t))
        for k in full:
            a = full[k].loc[t]
            b = part[k].loc[t].reindex(a.index)
            same = np.allclose(a.values, b.values, rtol=1e-6, atol=1e-9, equal_nan=True)
            if not same:
                bad.add(k)
        print(f"  {t}  {'✅' if not bad else '❌ ' + '、'.join(sorted(bad))}")
    return sorted(bad)


# ---------------------------------------------------------------- 文本报告
def _p(v, fmt="{:+.1%}"):
    return "—" if v is None else fmt.format(v)


def text_report(res: dict) -> str:
    h = res["main_horizon"]
    per = res["periods"]
    src = "历史成分股（无幸存者偏差）" if res.get("point_in_time") else "当前成分股（有幸存者偏差）"
    lines = [f"数据截至 {res['data_as_of']}，{res.get('source')}：{src}，"
             f"共 {res.get('codes_total')} 只，最新一天成分股 {res['universe']} 只",
             f"研究期 {per['research']['start']} ~ {per['research']['end']}　"
             f"验证期 {per['validate']['start']} ~ {per['validate']['end']}　"
             f"测试期 {'🔒 锁定' if per['test']['locked'] else str(per['test']['start']) + ' ~'}",
             "",
             f"按研究期 |ICIR({h}日)| 排序。IC 列 = 研究期日均 IC；「验证」= 验证期 {h} 日 IC，"
             f"✓ 表示方向和研究期一致。",
             f"最好组超额 = 方向对的那一组（每 {h} 天调仓）相对全市场的年化超额，已扣换手成本 "
             f"{res['round_trip_cost']:.1%}/次。",
             "",
             f"  {'因子':<12}{'IC1':>7}{'IC5':>7}{'IC20':>7}{'ICIR5':>7}{'t5':>6}"
             f"{'验证IC5':>9}   {'研究:最好组超额':>12}{'验证:最好组超额':>12}{'换手':>6}  名称"]

    def ir(r):
        s = r["ic"][h]["research"]
        return abs(s["ir"]) if s and s["ir"] is not None else -1

    for r in sorted(res["factors"], key=ir, reverse=True):
        ic = r["ic"]
        g = lambda hh, p="research": (ic[hh].get(p) or {}).get("mean")
        s5 = ic[h]["research"] or {}
        v5 = g(h, "validate")
        same = "" if v5 is None or s5.get("mean") is None else (
            "✓" if np.sign(v5) == np.sign(s5["mean"]) else "✗")
        qr, qv = r["quintile"].get("research") or {}, r["quintile"].get("validate") or {}
        lines.append(
            f"  {r['key']:<12}{_p(g(1), '{:+.3f}'):>7}{_p(g(5), '{:+.3f}'):>7}"
            f"{_p(g(20), '{:+.3f}'):>7}{_p(s5.get('ir'), '{:+.2f}'):>7}"
            f"{_p(s5.get('t'), '{:+.1f}'):>6}{_p(v5, '{:+.3f}'):>8} {same:<2}"
            f"{_p(qr.get('best_net')):>14}{_p(qv.get('best_net')):>14}"
            f"{_p(qr.get('turnover'), '{:.0%}'):>6}  {r['title']}")
    return "\n".join(lines)

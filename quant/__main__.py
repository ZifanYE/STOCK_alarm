"""
python -m quant list                                  列出策略和参数
python -m quant backtest green_shrink                 回测一个策略
python -m quant backtest all --start 2023-01-01       回测全部登记的策略
python -m quant backtest green_shrink --set hold_days=5 --set stop_loss=0.05
python -m quant paper                                 模拟盘推进到最新交易日
python -m quant export                                回测 + 模拟盘 → reports/platform/*.json
python -m quant check green_shrink                    检查策略有没有未来函数
python -m quant factors                               因子体检 → 打印表格 + reports/platform/factors.json
python -m quant factors --check                       先检查每个因子有没有未来函数
python -m quant combo                                 多因子组合对比（研究期/验证期，测试期锁住）
"""
import argparse
import sys

from .data import MarketData
from .engine import backtest
from .strategies import ACTIVE, STRATEGIES, build

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        out[k] = v
    return out


def _pct(v):
    return "—" if v is None else f"{v:+.1%}"


def cmd_list(_):
    for key, (name, params) in ACTIVE.items():
        s = build(key)
        print(f"  {key:<14} {s.title}　{s.params}\n  {'':<14} {s.description}")
    others = set(STRATEGIES) - {n for n, _ in ACTIVE.values()}
    if others:
        print(f"\n  已登记但未启用：{sorted(others)}")


def cmd_backtest(a):
    data = MarketData.research()
    keys = list(ACTIVE) if a.strategy == "all" else [a.strategy]
    print(f"数据 {data.source}：{data.dates[0]} ~ {data.dates[-1]}，{len(data.codes)} 只股票，"
          f"{'每天只在当天成分股里选' if data.point_in_time else '当前成分股（有幸存者偏差）'}\n")
    print(f"  {'策略':<14} {'总收益':>8} {'年化':>8} {'基准':>8} {'超额':>8} {'最大回撤':>8} "
          f"{'夏普':>6} {'交易':>5} {'胜率':>6} {'平均每笔':>8}")
    for k in keys:
        res = backtest(build(k, **_parse_set(a.set)), data, start=a.start, end=a.end,
                       capital=a.capital)
        m = res.metrics
        print(f"  {k:<14} {_pct(m['total_return']):>8} {_pct(m['annual_return']):>8} "
              f"{_pct(m.get('bench_return')):>8} {_pct(m.get('excess_return')):>8} "
              f"{_pct(m['max_drawdown']):>8} {m['sharpe'] or 0:>6.2f} {m.get('trades', 0):>5} "
              f"{_pct(m.get('win_rate')).lstrip('+'):>6} {_pct(m.get('avg_trade_return')):>8}")
    print(f"\n  区间 {res.start} ~ {res.end}（前 120 个交易日留作指标热身）")


def cmd_paper(a):
    from .paper import load_state, run
    data = MarketData.from_db()
    print(f"模拟盘：数据截至 {data.dates[-1]}")
    research = None
    if any(build(k).data_source == "research" for k in ACTIVE):
        try:
            research = MarketData.research()
            print(f"  universe.db 数据截至 {research.dates[-1]}")
        except Exception as e:                      # 研究库出问题不能挡住原有模拟盘
            print(f"  ⚠️  universe.db 读取失败：{e}")
    before = {k: load_state(k) for k in ACTIVE}
    run(data, research=research)
    if a.notify:
        _notify(before, data, research)


def _notify(before, data, research):
    """调仓摘要推企业微信。出任何错都不影响模拟盘本身。"""
    from .notify import NOTIFY, build as build_msg, events, send
    from .paper import load_state
    try:
        names = lambda c: (research.name(c) if research is not None else data.name(c))  # noqa: E731
        changes = {}
        for k in NOTIFY:
            if k not in ACTIVE:
                continue
            after = load_state(k)
            if after is None:
                continue
            ret = after["account"]["equity"] / after["capital"] - 1
            changes[k] = (build(k).title, ret, events(before.get(k), after, names))
        day = max((s["last_date"] for k in changes if (s := load_state(k))), default="")
        msg = build_msg(changes, day)
        if msg:
            print("\n" + msg)
            send(msg)
        else:
            print("  多因子模拟盘今天没有调仓，不推送")
    except Exception as e:
        print(f"  ⚠️  调仓推送出错（不影响模拟盘）：{e}")


def cmd_export(a):
    from .report import export
    live = MarketData.from_db()
    data = MarketData.research()
    export(data, out_dir=a.out, start=a.start, live=live)


def cmd_check(a):
    from .check import lookahead
    data = MarketData.research()
    keys = list(ACTIVE) if a.strategy == "all" else [a.strategy]
    failed = []
    for k in keys:
        print(f"{k}：")
        if lookahead(lambda: build(k), data, samples=a.samples):
            failed.append(k)
    print("\n❌ 有未来函数：" + "、".join(failed) if failed else "\n✅ 全部通过")
    sys.exit(1 if failed else 0)


def _clean(o):
    """JSON 不认 NaN/inf，也不认 numpy 类型。"""
    import math
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else round(o, 6)
    return o


def cmd_factors(a):
    import json
    import os
    from .research import check_lookahead, run, text_report
    data = MarketData.from_db() if a.biased else MarketData.research()
    if a.check:
        print("因子未来函数检查：")
        bad = check_lookahead(data, samples=a.samples)
        print("\n❌ 有未来函数：" + "、".join(bad) if bad else "\n✅ 全部通过\n")
        if bad:
            sys.exit(1)
    res = run(data, unlock_test=a.unlock_test)
    print(text_report(res))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "factors.json"), "w", encoding="utf-8") as f:
            json.dump(_clean(res), f, ensure_ascii=False, separators=(",", ":"))


def cmd_combo(a):
    from .combo import check, evaluate, text_report
    data = MarketData.research()
    keys = a.keys.split(",") if a.keys else None
    if a.check:
        print("组合未来函数检查（综合分 + 回归权重）：")
        bad = check(data, keys, samples=a.samples)
        print("\n❌ 有未来函数：" + "、".join(bad) if bad else "✅ 全部通过\n")
        if bad:
            sys.exit(1)
    print(text_report(evaluate(data, keys, top_n=a.top_n, unlock_test=a.unlock_test)))


def main():
    ap = argparse.ArgumentParser(prog="python -m quant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    b = sub.add_parser("backtest")
    b.add_argument("strategy", help="策略 key，或 all")
    b.add_argument("--start"); b.add_argument("--end")
    b.add_argument("--capital", type=float, default=1_000_000)
    b.add_argument("--set", action="append", metavar="参数=值", help="临时改参数，可多次")
    b.set_defaults(fn=cmd_backtest)
    pp = sub.add_parser("paper")
    pp.add_argument("--notify", action="store_true", help="多因子策略有调仓时推企业微信摘要")
    pp.set_defaults(fn=cmd_paper)
    e = sub.add_parser("export")
    e.add_argument("--out", default="reports/platform"); e.add_argument("--start")
    e.set_defaults(fn=cmd_export)
    c = sub.add_parser("check")
    c.add_argument("strategy", help="策略 key，或 all")
    c.add_argument("--samples", type=int, default=8)
    c.set_defaults(fn=cmd_check)
    f = sub.add_parser("factors")
    f.add_argument("--check", action="store_true", help="先做未来函数检查")
    f.add_argument("--samples", type=int, default=4)
    f.add_argument("--unlock-test", action="store_true", help="打开测试期（定稿时才用）")
    f.add_argument("--biased", action="store_true", help="强制用 market.db（当前成分股），对比幸存者偏差用")
    f.add_argument("--out", default="reports/platform", help="JSON 输出目录，空字符串=不写")
    f.set_defaults(fn=cmd_factors)
    cb = sub.add_parser("combo")
    cb.add_argument("--keys", help="只跑这些候选，逗号分隔")
    cb.add_argument("--check", action="store_true", help="先做未来函数检查")
    cb.add_argument("--samples", type=int, default=3)
    cb.add_argument("--top-n", type=int, default=25)
    cb.add_argument("--unlock-test", action="store_true", help="也看测试期（只对已定稿的组合用）")
    cb.set_defaults(fn=cmd_combo)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

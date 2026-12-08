"""
模拟盘调仓通知：只发简短摘要到企业微信，详细成交和持仓在网站「🧪 策略中心」看。

只在真的有变化时发：
  - 今天开盘按计划成交了（买了几只、卖了几只）
  - 今天收盘后算出明天要调仓（计划买入 / 卖出哪几只）
没有变化就不发。quant-daily 重跑同一天不会重复发（模拟盘没推进就没有新事件）。
"""
import os

import requests

NOTIFY = ["mf_balanced", "mf_select"]      # 推送这些策略的调仓
MAX_BYTES = 4000                            # 企业微信文本上限 4096 字节


def events(before: dict, after: dict, name) -> list[str]:
    """before/after：模拟盘推进前后的状态；name(code) → 股票名。返回这个策略的摘要行。"""
    old_last = (before or {}).get("last_date")
    if after is None or (before and old_last == after.get("last_date")):
        return []                                   # 模拟盘没推进：没有新事件
    acct = after["account"]
    lines = []
    trades = [t for t in acct["trades"] if old_last is None or t["date"] > old_last]
    buys = [t for t in trades if t["side"] == "buy"]
    sells = [t for t in trades if t["side"] == "sell"]
    if buys or sells:
        lines.append(f"  成交：买 {len(buys)} 只、卖 {len(sells)} 只")
        if sells:
            lines.append("    卖：" + "、".join(f"{t['name']}({t['ret']:+.1%})" for t in sells[:8])
                         + ("…" if len(sells) > 8 else ""))
        if buys:
            lines.append("    买：" + "、".join(t["name"] for t in buys[:8])
                         + ("…" if len(buys) > 8 else ""))
    pending = set(after.get("pending") or {})
    held = set(acct["positions"])
    plan_buy, plan_sell = sorted(pending - held), sorted(held - pending)
    if plan_buy or plan_sell:
        lines.append(f"  明日计划：买 {len(plan_buy)} 只、卖 {len(plan_sell)} 只")
        if plan_sell:
            lines.append("    卖：" + "、".join(name(c) for c in plan_sell[:8])
                         + ("…" if len(plan_sell) > 8 else ""))
        if plan_buy:
            lines.append("    买：" + "、".join(name(c) for c in plan_buy[:8])
                         + ("…" if len(plan_buy) > 8 else ""))
    return lines


def build(changes: dict, day: str) -> str | None:
    """changes：key → (title, 收益, 摘要行)。没有任何变动返回 None。"""
    blocks = []
    for key, (title, ret, lines) in changes.items():
        if lines:
            blocks.append(f"【{title}】累计 {ret:+.2%}\n" + "\n".join(lines))
    if not blocks:
        return None
    msg = f"📈 模拟盘调仓 {day}\n\n" + "\n\n".join(blocks) + "\n\n详细成交与持仓见网站「量化交易 → 🧪 策略中心」"
    while len(msg.encode()) > MAX_BYTES:                     # 保险：超长就截断
        msg = msg[: int(len(msg) * 0.9)] + "…"
    return msg


def send(msg: str) -> bool:
    hook = os.getenv("WECOM_HOOK", "").strip()
    if not hook:
        print("  （没有 WECOM_HOOK，只打印不推送）")
        return False
    try:
        res = requests.post(hook, json={"msgtype": "text", "text": {"content": msg}},
                            timeout=15).json()
    except Exception as e:
        print(f"  ❌ 推送异常：{e}")
        return False
    ok = res.get("errcode") == 0
    print("  ✅ 已推送调仓摘要" if ok else f"  ❌ 推送失败 {res}")
    return ok

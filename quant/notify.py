"""
模拟盘调仓通知：只推「多因子精选」，一行字，详细成交和持仓在网站「🧪 策略中心」看。

    多因子精选：今日买 2 只、卖 2 只，计划持有约 60 个交易日

只在当天真的有成交时发；没成交不发，quant-daily 重跑同一天也不会重复发。
「计划持有」= 这个策略回测里每笔交易的平均持有天数（来自上一次导出的 summary.json）；
它没有固定的卖出日，排名掉出前 keep_rank 才卖，所以只能给一个历史平均。
"""
import json
import os

import requests

NOTIFY = "mf_select"
SUMMARY = os.path.join("reports", "platform", "summary.json")


def new_trades(before: dict | None, after: dict | None) -> tuple[int, int]:
    """模拟盘这次推进新增的买入、卖出笔数。"""
    if after is None:
        return 0, 0
    old_last = (before or {}).get("last_date")
    if before and old_last == after.get("last_date"):
        return 0, 0                                   # 没推进：没有新成交
    trades = [t for t in after["account"]["trades"] if old_last is None or t["date"] > old_last]
    return (sum(t["side"] == "buy" for t in trades), sum(t["side"] == "sell" for t in trades))


def hold_days(key: str = NOTIFY) -> float | None:
    try:
        with open(SUMMARY, encoding="utf-8") as f:
            for s in json.load(f)["strategies"]:
                if s["key"] == key:
                    return s["backtest"].get("avg_hold_days")
    except Exception:
        pass
    return None


def build(title: str, buys: int, sells: int, days: float | None) -> str | None:
    if not buys and not sells:
        return None
    hold = f"计划持有约 {days:.0f} 个交易日" if days else "至少持有一周（每周调仓）"
    return f"{title}：今日买 {buys} 只、卖 {sells} 只，{hold}"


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
    print("  ✅ 已推送" if ok else f"  ❌ 推送失败 {res}")
    return ok

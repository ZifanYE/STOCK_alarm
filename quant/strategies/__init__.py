"""
策略登记处。新增策略：写一个 Strategy 子类，加进 STRATEGIES 即可；
想让它每天自动回测 + 跑模拟盘，再加进 ACTIVE。
"""
from .macd import LowCross, Divergence, MacdCombo, GreenShrink
from .multifactor import MultiFactor

STRATEGIES = {cls.name: cls for cls in (LowCross, Divergence, MacdCombo, GreenShrink, MultiFactor)}

# 每天自动回测 + 模拟盘的策略（名字 → 参数）。同一个类可以用不同参数登记多次，key 要不同。
ACTIVE = {
    "low_cross": ("low_cross", {}),
    "divergence": ("divergence", {}),
    "macd_combo": ("macd_combo", {}),
    "green_shrink": ("green_shrink", {}),
    # 2026-12-08 用 python -m quant combo 在研究期/验证期上选定（测试期未参与挑选）
    "mf_balanced": ("multifactor", {
        "factors": {"turn_20": -0.5, "range_20": -0.5, "vol_20": -0.5, "vol_60": -0.5,
                    "bp": 1.0, "ep": 1.0},
        "mode": "fixed", "top_n": 25, "keep_rank": 40, "rebalance": 5}),
    # 精选版：同一组因子，只拿 10 只、每个行业最多 2 只、每周第一个交易日收盘后调仓
    "mf_select": ("multifactor", {
        "factors": {"turn_20": -0.5, "range_20": -0.5, "vol_20": -0.5, "vol_60": -0.5,
                    "bp": 1.0, "ep": 1.0},
        "mode": "fixed", "top_n": 10, "keep_rank": 20, "weekly": True, "max_per_industry": 2}),
}


def build(key: str, **overrides):
    """按 ACTIVE 里的 key（或直接按策略名）造一个策略实例。"""
    name, params = ACTIVE.get(key, (key, {}))
    if name not in STRATEGIES:
        raise KeyError(f"没有策略 {key}，可用：{sorted(set(ACTIVE) | set(STRATEGIES))}")
    s = STRATEGIES[name](**{**params, **overrides})
    s.key = key
    if key == "mf_balanced":
        s.title = "多因子：低波动+估值"
        s.description = ("低换手、低振幅、低波动（合占一半）+ 低 PB、低 PE（合占一半），"
                         "每周买综合分前 25 只等权；已持有的排名还在前 40 就不卖。")
    elif key == "mf_select":
        s.title = "多因子精选：10 只"
        s.description = ("和「低波动+估值」同一套打分，但只拿前 10 只、每个行业最多 2 只，"
                         "每周第一个交易日收盘后调仓；已持有的排名还在前 20 就不卖。")
    return s

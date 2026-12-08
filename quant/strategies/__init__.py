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
}


def build(key: str, **overrides):
    """按 ACTIVE 里的 key（或直接按策略名）造一个策略实例。"""
    name, params = ACTIVE.get(key, (key, {}))
    if name not in STRATEGIES:
        raise KeyError(f"没有策略 {key}，可用：{sorted(set(ACTIVE) | set(STRATEGIES))}")
    s = STRATEGIES[name](**{**params, **overrides})
    s.key = key
    return s

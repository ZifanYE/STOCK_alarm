"""把 signals.py 里现有的每日推送信号包装成可回测、可模拟盘的策略。"""
import pandas as pd

import signals as sig
from ..strategy import SignalStrategy


class LowCross(SignalStrategy):
    name = "low_cross"
    title = "低位金叉"
    description = "DIF 在零轴下方上穿 DEA 就买。"

    def signal(self, df):
        return sig.is_low_cross(df).astype(float)


class Divergence(SignalStrategy):
    name = "divergence"
    title = "底背离"
    description = "价格创新低、DIF 没创新低（确认日才可知，无未来函数）就买。"

    def signal(self, df):
        return sig.bullish_divergence(df).astype(float)


class MacdCombo(SignalStrategy):
    name = "macd_combo"
    title = "金叉或底背离"
    description = "低位金叉、底背离任一出现就买；两个同时出现的优先。"

    def signal(self, df):
        return sig.is_low_cross(df).astype(float) + sig.bullish_divergence(df).astype(float)


class GreenShrink(SignalStrategy):
    name = "green_shrink"
    title = "绿柱缩短"
    description = "零轴下长绿柱（≥常态 2 倍）明显缩短（≥20%）就买，绿柱越长越优先。"
    defaults = {**SignalStrategy.defaults, "ratio": 2.0, "min_shrink": 0.20}

    def signal(self, df):
        g = sig.green_shrink(df, ratio=self.params["ratio"],
                             min_shrink=self.params["min_shrink"])
        return g["strength"].where(g["flag"], 0.0).fillna(0.0)

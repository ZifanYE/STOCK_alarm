"""
因子库：每个因子把行情变成一张「日期 × 代码」的打分表。

规矩：
  - t 日的值只能用到 t 日收盘为止的数据（rolling / shift(正数)，绝不 shift(负数)）。
    python -m quant factors --check 会用截断数据逐个核对。
  - t 日停牌（没有收盘价）的格子为 NaN —— 当天买不了，不参与打分。
  - 因子只给「原始方向」，比如 ret_5 就是近 5 日涨幅；它和未来收益是正相关还是负相关
    （动量还是反转），交给 research.py 用数据回答，不预设。

加新因子：写一个 f(d: MarketData) -> DataFrame 的函数，用 @factor 登记即可。
"""
import numpy as np
import pandas as pd

from .data import MarketData

FACTORS: dict[str, dict] = {}


def factor(key: str, title: str, group: str, desc: str, needs: tuple = ()):
    """needs：需要的额外字段（如 turn、pe_ttm），数据里没有时自动跳过这个因子。"""
    def deco(fn):
        FACTORS[key] = {"key": key, "title": title, "group": group, "desc": desc, "fn": fn,
                        "needs": needs}
        return fn
    return deco


def available(d: MarketData) -> list[str]:
    return [k for k, f in FACTORS.items() if all(getattr(d, n, None) is not None for n in f["needs"])]


# ---------------------------------------------------------------- 公共中间量
class _Base:
    """同一份行情的中间量只算一次。"""

    def __init__(self, d: MarketData):
        self.d = d
        self.c = d.close
        self.cf = d.close_ffill
        # traded：当天有交易 —— 算历史窗口（波动、均量…）用它，调入指数前的历史也要算
        # live：当天有交易且是当天的成分股 —— 只用来遮最终打分
        self.traded = d.close.notna()
        self.live = self.traded & d.universe
        ret = self.cf.pct_change(fill_method=None)
        self.ret = ret.where(self.traded)               # 停牌日没有收益
        # universe.db 有真实成交额；market.db 只能用 前复权价×成交量 近似
        amt = d.amount if d.amount is not None else d.close * d.volume
        self.amount = amt.where(self.traded)

    def mask(self, f: pd.DataFrame) -> pd.DataFrame:
        return f.replace([np.inf, -np.inf], np.nan).where(self.live)

    def ret_n(self, n: int) -> pd.DataFrame:
        return self.cf / self.cf.shift(n) - 1


_cache: dict[int, _Base] = {}


def _b(d: MarketData) -> _Base:
    k = id(d)
    if k not in _cache:
        _cache.clear()
        _cache[k] = _Base(d)
    return _cache[k]


def _ema(x: pd.DataFrame, span: int) -> pd.DataFrame:
    return x.ewm(span=span, adjust=False).mean()


# ---------------------------------------------------------------- 动量 / 反转
@factor("ret_5", "近5日涨幅", "动量/反转", "收盘价 5 个交易日的涨跌幅")
def ret_5(d):
    b = _b(d); return b.mask(b.ret_n(5))


@factor("ret_20", "近20日涨幅", "动量/反转", "收盘价 20 个交易日的涨跌幅")
def ret_20(d):
    b = _b(d); return b.mask(b.ret_n(20))


@factor("mom_60", "中期动量(60日去近20日)", "动量/反转", "t-60 → t-20 的涨幅，剔除最近一个月")
def mom_60(d):
    b = _b(d); return b.mask(b.cf.shift(20) / b.cf.shift(60) - 1)


@factor("mom_250", "长期动量(250日去近20日)", "动量/反转", "t-250 → t-20 的涨幅，剔除最近一个月")
def mom_250(d):
    b = _b(d); return b.mask(b.cf.shift(20) / b.cf.shift(250) - 1)


@factor("ind_ret_20", "行业内相对涨幅(20日)", "动量/反转", "近 20 日涨幅减去同行业平均")
def ind_ret_20(d):
    b = _b(d)
    r = b.mask(b.ret_n(20))
    ind = pd.Series({c: d.industry.get(c, "未分类") for c in r.columns})
    mean = r.T.groupby(ind).transform("mean").T
    return r - mean


# ---------------------------------------------------------------- 波动 / 风险
@factor("vol_20", "20日波动率", "波动", "近 20 日日收益率的标准差")
def vol_20(d):
    b = _b(d); return b.mask(b.ret.rolling(20, min_periods=15).std())


@factor("vol_60", "60日波动率", "波动", "近 60 日日收益率的标准差")
def vol_60(d):
    b = _b(d); return b.mask(b.ret.rolling(60, min_periods=45).std())


@factor("max_ret_20", "20日最大单日涨幅", "波动", "近 20 日里涨得最多的那天的涨幅（彩票效应）")
def max_ret_20(d):
    b = _b(d); return b.mask(b.ret.rolling(20, min_periods=15).max())


@factor("range_20", "20日平均振幅", "波动", "近 20 日 (最高-最低)/收盘 的均值")
def range_20(d):
    b = _b(d)
    amp = (d.high - d.low) / d.close
    return b.mask(amp.rolling(20, min_periods=15).mean())


# ---------------------------------------------------------------- 量价
@factor("vol_ratio", "量比(5日/20日)", "量价", "近 5 日均量 / 近 20 日均量")
def vol_ratio(d):
    b = _b(d)
    v = d.volume.where(b.traded)
    return b.mask(v.rolling(5, min_periods=4).mean() / v.rolling(20, min_periods=15).mean())


@factor("pv_corr", "量价相关性(20日)", "量价", "近 20 日收盘价与成交量的相关系数")
def pv_corr(d):
    b = _b(d)
    v = d.volume.where(b.traded)
    return b.mask(b.c.rolling(20, min_periods=15).corr(v))


@factor("illiq", "非流动性(Amihud)", "量价", "近 20 日 |日收益| / 成交额 的均值，越大越难交易")
def illiq(d):
    b = _b(d)
    x = b.ret.abs() / (b.amount / 1e8)
    return b.mask(x.rolling(20, min_periods=15).mean())


@factor("amount_20", "20日平均成交额(对数)", "量价", "近 20 日成交额均值取对数，近似规模/流动性")
def amount_20(d):
    b = _b(d); return b.mask(np.log(b.amount.rolling(20, min_periods=15).mean()))


# ---------------------------------------------------------------- 换手 / 估值（只有 universe.db 有）
@factor("turn_20", "20日平均换手率", "量价", "近 20 日换手率均值", needs=("turn",))
def turn_20(d):
    b = _b(d); return b.mask(d.turn.where(b.traded).rolling(20, min_periods=15).mean())


@factor("turn_chg", "换手率变化(5日/60日)", "量价", "近 5 日均换手 / 近 60 日均换手", needs=("turn",))
def turn_chg(d):
    b = _b(d)
    t = d.turn.where(b.traded)
    return b.mask(t.rolling(5, min_periods=4).mean() / t.rolling(60, min_periods=45).mean())


@factor("ep", "盈利收益率(1/PE)", "估值", "市盈率TTM 的倒数；亏损公司为负，越大越便宜", needs=("pe_ttm",))
def ep(d):
    b = _b(d); return b.mask(1 / d.pe_ttm)


@factor("bp", "账面市值比(1/PB)", "估值", "市净率的倒数，越大越便宜", needs=("pb_mrq",))
def bp(d):
    b = _b(d)
    pb = d.pb_mrq.where(d.pb_mrq > 0)
    return b.mask(1 / pb)


@factor("mktcap", "流通市值(对数，估算)", "规模", "成交额 / 换手率 ≈ 流通市值，取对数", needs=("turn", "amount"))
def mktcap(d):
    b = _b(d)
    cap = (b.amount / (d.turn / 100)).where(d.turn > 0)
    return b.mask(np.log(cap.rolling(20, min_periods=10).median()))


# ---------------------------------------------------------------- 技术形态
@factor("ma20_dev", "偏离20日均线", "技术", "收盘 / 20 日均线 - 1")
def ma20_dev(d):
    b = _b(d); return b.mask(b.c / b.cf.rolling(20, min_periods=15).mean() - 1)


@factor("ma60_dev", "偏离60日均线", "技术", "收盘 / 60 日均线 - 1")
def ma60_dev(d):
    b = _b(d); return b.mask(b.c / b.cf.rolling(60, min_periods=45).mean() - 1)


@factor("high_250", "距250日最高", "技术", "收盘 / 近 250 日最高收盘 - 1（≤0）")
def high_250(d):
    b = _b(d); return b.mask(b.c / b.cf.rolling(250, min_periods=200).max() - 1)


@factor("pos_20", "20日区间位置", "技术", "(收盘-20日最低)/(20日最高-20日最低)，0=最低 1=最高")
def pos_20(d):
    b = _b(d)
    lo, hi = d.low.rolling(20, min_periods=15).min(), d.high.rolling(20, min_periods=15).max()
    return b.mask((b.c - lo) / (hi - lo))


@factor("rsi_14", "RSI(14)", "技术", "14 日相对强弱指标")
def rsi_14(d):
    b = _b(d)
    r = b.ret.fillna(0.0)
    up = r.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-r).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    return b.mask(100 - 100 / (1 + up / dn))


# ---------------------------------------------------------------- MACD 连续值
def _macd(d):
    cf = _b(d).cf
    dif = _ema(cf, 12) - _ema(cf, 26)
    dea = _ema(dif, 9)
    return dif, dea, (dif - dea) * 2


@factor("macd_dif", "MACD DIF/价格", "MACD", "DIF 除以收盘价，>0 在零轴上方")
def macd_dif(d):
    b = _b(d); dif, _, _ = _macd(d); return b.mask(dif / b.cf)


@factor("macd_hist", "MACD 柱/价格", "MACD", "MACD 柱除以收盘价，<0 为绿柱")
def macd_hist(d):
    b = _b(d); _, _, h = _macd(d); return b.mask(h / b.cf)


@factor("macd_slope", "MACD 柱3日变化", "MACD", "(今日柱 - 3日前柱)/收盘价，>0 说明柱在变长(红)或缩短(绿)")
def macd_slope(d):
    b = _b(d); _, _, h = _macd(d); return b.mask((h - h.shift(3)) / b.cf)


# ---------------------------------------------------------------- 统一接口
def compute(d: MarketData, keys=None) -> dict[str, pd.DataFrame]:
    keys = keys or available(d)
    out = {k: FACTORS[k]["fn"](d).reindex(index=d.close.index, columns=d.close.columns)
           for k in keys}
    _cache.clear()
    return out


def standardize(f: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """每天截面：中位数去极值（±clip 个 MAD）后做 z-score。组合因子前用。"""
    med = f.median(axis=1)
    mad = f.sub(med, axis=0).abs().median(axis=1) * 1.4826
    lo, hi = med - clip * mad, med + clip * mad
    g = f.clip(lo, hi, axis=0)
    sd = g.std(axis=1)
    sd = sd.where(sd > 1e-9 * (g.abs().mean(axis=1) + 1e-12))    # 截面几乎全一样：没有区分度
    return g.sub(g.mean(axis=1), axis=0).div(sd, axis=0)

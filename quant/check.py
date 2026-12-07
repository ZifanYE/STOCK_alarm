"""
未来函数检查：python -m quant check <策略>

原理：在若干个历史日期 t 上，分别用「完整数据」和「只截到 t 的数据」准备策略，
从空仓出发问它 t 收盘后想买什么。两者必须一致 —— 不一致说明策略偷看了 t 之后的数据，
回测结果不可信。新写的策略上线前都应该过一遍。
"""
import numpy as np

from .broker import Account
from .data import EXTRA, MarketData
from .strategy import Context


def truncate(data: MarketData, end: str) -> MarketData:
    """只保留 end 及以前的数据（成分股名单也一起截断）。"""
    import pandas as pd
    fields = MarketData.FIELDS + [f for f in EXTRA if getattr(data, f) is not None]
    df = pd.concat([getattr(data, f).loc[:end].stack().rename(f) for f in fields], axis=1)
    df = df.dropna(subset=["close"]).reset_index()
    df.columns = ["date", "code", *fields]
    meta = pd.DataFrame({"code": list(data.names), "name": list(data.names.values()),
                         "industry": [data.industry.get(c, "") for c in data.names]})
    return MarketData(df, meta, universe=data.universe.loc[:end] if data.point_in_time else None,
                      source=data.source)


def lookahead(make_strategy, data: MarketData, samples: int = 8, seed: int = 0) -> list[str]:
    """返回出问题的日期列表；空列表 = 通过。"""
    full = make_strategy()
    full.prepare(data)
    rng = np.random.default_rng(seed)
    cand = data.dates[200:-1]
    dates = sorted(rng.choice(cand, size=min(samples, len(cand)), replace=False))
    bad = []
    for d in dates:
        t = make_strategy()
        t.prepare(truncate(data, d))
        a = full.targets(Context(d, data, Account(cash=1e6)))
        b = t.targets(Context(d, truncate(data, d), Account(cash=1e6)))
        ok = a == b
        print(f"  {d}  完整数据 {len(a)} 只 / 截断数据 {len(b)} 只  {'✅' if ok else '❌'}")
        if not ok:
            bad.append(d)
    return bad

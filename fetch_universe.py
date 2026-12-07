# fetch_universe.py
"""
历史成分股数据库 data/universe.db —— 给回测和因子研究用，消除幸存者偏差。

和每日推送用的 market.db 完全分开：
  market.db    当前沪深300 成分股，前复权，daily.py 推送用（不动它）
  universe.db  2021 年以来「任何时候进过沪深300」的全部股票 + 每天的成分股名单，
               quant 回测/因子体检用；每天只在「当天」的成分股里选股

和 market.db 的另外两点不同：
  1. 存**后复权**价格。后复权的历史价格永远不变，增量更新不会在除权日造出假跳空；
     读取时再按每只票最新的复权因子换算成前复权（见 quant/data.py）。
  2. 多抓几个字段：成交额(元)、换手率(%)、市盈率TTM、市净率MRQ、是否ST。

用法：
    python fetch_universe.py            # 首次全量（约 10~20 分钟），之后增量
    python fetch_universe.py --limit 5  # 试水
    python fetch_universe.py --budget 20  # 最多跑 20 分钟，没抓完的下次接着抓

首次全量要等所有股票都抓过一遍，才在 info 表里记 complete=1；
在那之前 quant 的回测/因子研究不会用这个库（退回 market.db）。
"""
import os
import sys
import time
import sqlite3
import argparse
import datetime

import baostock as bs
import pandas as pd

from fetch_bs import beijing_today, to_bs_code, rs_to_df, check, fetch_industries

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

DB_PATH = os.path.join("data", "universe.db")
START_DATE = "2021-01-01"
FIELDS = "date,open,high,low,close,volume,amount,turn,peTTM,pbMRQ,isST,tradestatus"
NUM = ["open", "high", "low", "close", "volume", "amount", "turn", "peTTM", "pbMRQ"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily (
    code TEXT NOT NULL, date TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL,      -- 后复权
    volume REAL, amount REAL, turn REAL,             -- 股数 / 元 / %
    pe_ttm REAL, pb_mrq REAL, is_st INTEGER,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS meta (
    code TEXT PRIMARY KEY, name TEXT, kind TEXT DEFAULT 'stock', industry TEXT,
    last_date TEXT,
    back_factor REAL,        -- 最新一天 后复权价 / 实际价；后复权 ÷ 它 = 前复权
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS members (           -- 沪深300 成分股，从 eff_date 起生效
    eff_date TEXT NOT NULL, code TEXT NOT NULL, name TEXT,
    PRIMARY KEY (eff_date, code)
);
CREATE TABLE IF NOT EXISTS info (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX IF NOT EXISTS idx_daily_code ON daily(code);
"""


def connect() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


# =============================================================================
# 成分股历史
# =============================================================================
def update_members(conn, today: datetime.date) -> None:
    """
    每周查一次成分股快照（baostock 返回的 updateDate 是这一版名单的生效日），
    按 updateDate 去重存库。指数半年调一次，周频足够不漏。
    已经存过的日期不重查，只补最近的。
    """
    have = conn.execute("SELECT MAX(eff_date) FROM members").fetchone()[0]
    d = pd.Timestamp(START_DATE) if not have else pd.Timestamp(have) - pd.Timedelta(days=14)
    seen = {r[0] for r in conn.execute("SELECT DISTINCT eff_date FROM members")}
    added = 0
    while d.date() <= today:
        df = rs_to_df(check(bs.query_hs300_stocks(date=d.strftime("%Y-%m-%d")), "沪深300成分股"))
        if not df.empty:
            eff = df["updateDate"].iloc[0]
            if eff not in seen:
                rows = [(eff, c.split(".")[1], n) for c, n in zip(df["code"], df["code_name"])]
                conn.executemany("INSERT OR REPLACE INTO members VALUES (?,?,?)", rows)
                conn.commit()
                seen.add(eff)
                added += 1
                print(f"  成分股名单 {eff} 生效（{len(rows)} 只）")
        d += pd.Timedelta(days=7)
    print(f"✅ 成分股历史：共 {len(seen)} 版名单，本次新增 {added} 版")


def set_info(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO info VALUES (?,?)", (key, str(value)))
    conn.commit()


def is_complete(conn) -> bool:
    r = conn.execute("SELECT value FROM info WHERE key='complete'").fetchone()
    return bool(r and r[0] == "1")


def gh_output(**kw):
    """在 GitHub Actions 里把结果写给后续步骤用"""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            for k, v in kw.items():
                f.write(f"{k}={v}\n")


def all_member_codes(conn) -> list[tuple[str, str]]:
    rows = conn.execute("SELECT code, name, MAX(eff_date) FROM members GROUP BY code").fetchall()
    return [(c, n) for c, n, _ in rows]


# =============================================================================
# 行情
# =============================================================================
def _query(code, start, end, flag, fields=FIELDS) -> pd.DataFrame:
    rs = bs.query_history_k_data_plus(to_bs_code(code), fields, start_date=start,
                                      end_date=end, frequency="d", adjustflag=flag)
    if rs.error_code != "0":
        raise RuntimeError(f"[{rs.error_code}] {rs.error_msg}")
    return rs_to_df(rs)


def fetch(code: str, start: str, end: str) -> tuple[pd.DataFrame | None, float | None]:
    """返回 (后复权日线, 复权因子)。复权因子 = 最后一天 后复权收盘 / 不复权收盘。"""
    df = _query(code, start, end, "1")
    if df.empty:
        return None, None
    df = df[df["tradestatus"] == "1"].copy()
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(int)
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    if df.empty:
        return None, None

    last = df["date"].iloc[-1]
    raw = _query(code, last, last, "3", "date,close")
    factor = None
    if not raw.empty:
        rc = pd.to_numeric(raw["close"].iloc[0], errors="coerce")
        if rc and rc > 0:
            factor = float(df["close"].iloc[-1]) / float(rc)
    return df, factor


def upsert(conn, code, df):
    rows = [(code, r.date, r.open, r.high, r.low, r.close, r.volume, r.amount, r.turn,
             r.peTTM, r.pbMRQ, int(r.isST)) for r in df.itertuples(index=False)]
    conn.executemany("INSERT OR REPLACE INTO daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     [tuple(None if (isinstance(v, float) and v != v) else v for v in row)
                      for row in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只，试水用")
    ap.add_argument("--budget", type=float, default=0,
                    help="最多跑多少分钟（0=不限）；到点就停，进度已存库，下次接着抓")
    args = ap.parse_args()

    lg = bs.login()
    if lg.error_code != "0":
        print(f"❌ baostock 登录失败: {lg.error_msg}")
        sys.exit(1)

    try:
        conn = connect()
        today = beijing_today()
        end = today.strftime("%Y-%m-%d")
        update_members(conn, today)

        codes = all_member_codes(conn)
        if args.limit:
            codes = codes[: args.limit]
        print(f"\n共 {len(codes)} 只历史成分股\n")

        ok = skip = empty = fail = 0
        t0 = time.time()
        cut = False
        for i, (code, name) in enumerate(codes, 1):
            if args.budget and time.time() - t0 > args.budget * 60:
                cut = True
                print(f"\n⏸  已用满 {args.budget:.0f} 分钟，停在第 {i}/{len(codes)} 只；进度已存，下次接着抓")
                break
            r = conn.execute("SELECT last_date FROM meta WHERE code=?", (code,)).fetchone()
            last = r[0] if r else None
            if last and last >= end:
                skip += 1
                continue
            # 后复权历史不会变，增量只需从上次日期往前留几天余量
            start = (pd.Timestamp(last) - pd.Timedelta(days=5)).strftime("%Y-%m-%d") if last \
                else START_DATE
            try:
                df, factor = fetch(code, start, end)
                if df is None:
                    empty += 1
                    # 退市/长期停牌的票：记下已查过，避免每天重查全量
                    conn.execute(
                        "INSERT INTO meta (code,name,last_date,updated_at) "
                        "VALUES (?,?,?,datetime('now')) ON CONFLICT(code) DO UPDATE SET "
                        "updated_at=excluded.updated_at", (code, name, last))
                    conn.commit()
                    continue
                upsert(conn, code, df)
                conn.execute(
                    "INSERT INTO meta (code,name,kind,last_date,back_factor,updated_at) "
                    "VALUES (?,?,'stock',?,?,datetime('now')) ON CONFLICT(code) DO UPDATE SET "
                    "name=excluded.name, last_date=excluded.last_date, "
                    "back_factor=COALESCE(excluded.back_factor, meta.back_factor), "
                    "updated_at=excluded.updated_at",
                    (code, name, df["date"].iloc[-1], factor))
                conn.commit()
                ok += 1
                if i % 25 == 0 or args.limit:
                    el = time.time() - t0
                    print(f"[{i:3}/{len(codes)}] {name}({code}) {len(df)}行 截至{df['date'].iloc[-1]}"
                          f"　复权因子 {factor}　已用{el:.0f}s 预计还要{el / i * (len(codes) - i):.0f}s")
            except Exception as e:
                fail += 1
                print(f"[{i:3}/{len(codes)}] ❌ {name}({code}) {e}")

        if not cut and not args.limit:
            set_info(conn, "complete", 1)   # 全部股票至少抓过一遍
        print(f"\n{'暂停' if cut else '完成'}：成功 {ok}｜跳过 {skip}｜无数据 {empty}｜失败 {fail}"
              f"｜耗时 {(time.time() - t0) / 60:.1f} 分钟")

        try:
            ind = fetch_industries()
            conn.executemany("UPDATE meta SET industry=? WHERE code=?",
                             [(v, k) for k, v in ind.items()])
            conn.commit()
        except Exception as e:
            print(f"⚠️  行业标签更新失败: {e}")

        n_row, lo, hi = conn.execute("SELECT COUNT(*), MIN(date), MAX(date) FROM daily").fetchone()
        n_code = conn.execute("SELECT COUNT(DISTINCT code) FROM daily").fetchone()[0]
        no_f = conn.execute("SELECT COUNT(*) FROM meta WHERE back_factor IS NULL").fetchone()[0]
        done = is_complete(conn)
        print(f"\n库存：{n_code} 只，{n_row} 行，{lo} ~ {hi}；缺复权因子 {no_f} 只；"
              f"{'首次全量已完成' if done else '首次全量还没抓完，回测暂不使用本库'}")
        gh_output(complete=str(done).lower())
        if fail > len(codes) * 0.1:
            sys.exit(1)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()

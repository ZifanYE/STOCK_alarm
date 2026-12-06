"""
quant —— 策略回测 / 模拟盘平台。

分层（自下而上）：
    data.py      行情：从 market.db 读成「日期 × 代码」的宽表
    strategy.py  策略基类：给定当天收盘为止的数据，输出明天开盘的目标持仓
    broker.py    模拟券商：按 A 股规则成交（T+1、涨跌停、100 股一手、佣金印花税滑点）
    engine.py    每日一步 run_day()：回测和模拟盘共用，保证「回测的就是实盘跑的」
    metrics.py   绩效：收益、回撤、夏普、超额、胜率
    paper.py     模拟盘：账户状态存在 data/paper/*.json，每天往前推进一天
    report.py    导出 JSON 给 Astock 网站展示
    strategies/  具体策略，在 strategies/__init__.py 里登记

命令行：python -m quant --help
"""

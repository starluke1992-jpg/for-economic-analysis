"""中国 2022-2026 年实际数据，以及由此构造的模型输入路径。

未特别注明的数字来自国家统计局、财政部、人民银行和中指研究院的公开发布。
标 (记忆) 的数字没有找到原始出处核对，引用前请查证。
"""

import numpy as np

YEARS = np.arange(2022, 2027)

# 百城二手住宅价格的季度环比 (%)，中指研究院。2022、2023 年只有全年数，在年内均摊；
# 2022 年的 -0.77% 由“2023 年跌 3.53%，跌幅比上年扩大 2.76 个百分点”倒推；
# 2024 年四季度由全年 -7.26% 倒推；2026 年四季度 = 10 月、11 月实际值，12 月按 11 月的 -0.59% 外推。
HOUSE_ANNUAL = {2022: -0.77, 2023: -3.53}
HOUSE_QUARTERLY = {2024: [-1.48, -2.16, -2.13, None], 2025: [-1.51, -2.12, -2.26, -2.73],
                   2026: [-1.72, -1.20, -1.48, None]}
HOUSE_2024, HOUSE_2026_OCT, HOUSE_MONTHLY = -7.26, -4.92, -0.59

GDP_GROWTH = np.array([3.0, 5.2, 5.0, 5.0, 4.6])           # 实际增速；2026 为前三季度
NOMINAL_GDP = np.array([123.4, 129.43, 134.81, 140.19, 148.2])   # 万亿元，经普修订口径；2022 (记忆)，2026 按 5.7% 名义增速推算
NOMINAL_GDP_2021 = 117.4                                    # (记忆)
DEFLATOR = np.array([1.9, -0.5, -0.8, -1.0, 1.0])          # GDP 平减指数，由名义与实际增速倒算；2026 为前三季度均值
LPR = np.array([4.30, 4.20, 3.60, 3.50, 3.50])             # 5 年期，年末
LPR_2021 = 4.65
MORTGAGE = np.array([38.80, 38.17, 37.68, 37.01, 35.91])   # 万亿元，年末；2022 由 2023 年同比 -1.6% 倒推，2026 为三季度末
MORTGAGE_2021 = 38.32
LAND = np.array([6.69, 5.80, 4.87, 4.15, 3.22])            # 土地出让收入，万亿元；2022 由同比 -23.3% 推算，2026 按 -22.5% 推算
LAND_2021 = 8.70
PROPERTY_INVESTMENT = np.array([-10.0, -9.6, -10.6, -17.2, -22.1])   # 可比口径同比；2026 为 1-11 月
HOME_SALES_2021 = 18.19                                     # 万亿元
HOME_SALES = np.array([-26.7, -6.5, -17.1, -12.6, -14.7])  # 新房销售额同比；2026 为 1-11 月
CONSUMPTION_SHARE = {2021: 38.2, 2024: 39.9}               # 居民消费率；2021 (记忆)
HIGH_TECH = np.array([7.4, 2.7, 8.9, 9.4, 14.3])           # 高技术制造业增加值增速；2026 为前三季度
IT_SERVICES = np.array([9.1, 11.9, 10.9, 11.1, 10.4])      # 信息服务业增加值增速；2026 为前三季度
TECH_GROWTH = (HIGH_TECH + IT_SERVICES) / 2                # 两者 2021 年规模相近，取简单平均


def house_quarters():
    """2022-2026 年共 20 个季度的环比 (小数)。"""
    out = []
    for year in (2022, 2023):
        out += [(1 + HOUSE_ANNUAL[year] / 100) ** 0.25 - 1] * 4
    totals = {2024: 1 + HOUSE_2024 / 100,
              2026: (1 + HOUSE_2026_OCT / 100) * (1 + HOUSE_MONTHLY / 100) ** 2}
    for year, quarters in HOUSE_QUARTERLY.items():
        known = [q / 100 for q in quarters if q is not None]
        if len(known) == 3:
            known.append(totals[year] / np.prod(1 + np.array(known)) - 1)
        out += known
    return np.array(out)


def house_price_path(periods, next_year=-3.0):
    """百城实际路径；2027 年全年下跌 next_year (%)，此后走平。"""
    q = np.concatenate([house_quarters(), [(1 + next_year / 100) ** 0.25 - 1] * 4,
                        np.zeros(max(periods - 24, 0))])
    return np.cumprod(1 + q)[:periods]


def smooth_quarters(annual_log):
    """把年均对数水平插成平滑的季度路径，起点为 0，且每年均值不变。"""
    n = 4 * len(annual_log)
    second = np.diff(np.eye(n + 1), n=2, axis=0)
    constraints = np.zeros((len(annual_log) + 1, n + 1))
    constraints[0, 0] = 1
    for y in range(len(annual_log)):
        constraints[y + 1, 4 * y + 1:4 * y + 5] = 0.25
    m = len(constraints)
    kkt = np.block([[second.T @ second, constraints.T], [constraints, np.zeros((m, m))]])
    rhs = np.concatenate([np.zeros(n + 1), [0.0], annual_log])
    return np.linalg.solve(kkt, rhs)[1:n + 1]


def tech_path(periods, trend, later=0.10):
    """科技部门实际产出，相对趋势；2027 年起年增 later。"""
    growth = np.concatenate([TECH_GROWTH / 100, np.full(max(periods // 4 - 5, 0), later)])
    return np.exp(smooth_quarters(np.cumsum(np.log((1 + growth) / (1 + trend)))))[:periods]


def investment_path(periods, trend):
    """房地产开发投资的实际值，相对趋势；2026 年之后不设目标。"""
    real = np.log(1 + PROPERTY_INVESTMENT / 100) - np.log(1 + DEFLATOR / 100) - np.log(1 + trend)
    path = np.exp(smooth_quarters(np.cumsum(real)))
    return np.concatenate([path, np.full(max(periods - 20, 0), np.nan)])[:periods]

"""用 2021-2025 年数据拟合 6 个最关键、又无法直接观测的参数。

运行：python dsge/china_calibrate.py（约 1 分钟）。结果已四舍五入写入 ChinaParams。
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

from china_model import ChinaParams, simulate

TREND = 0.05    # 年趋势增速：据此“房价跌 + 科技 10%”情景 2022-2025 年均增 4.5%，接近实际的约 4.6%
GDP21, GDP25 = 117.4, 140.19    # 名义 GDP，万亿元


def house_price_path(periods, annual=0.13, total=0.38):
    """每年跌 annual，直到累计跌幅达到 total，之后走平。"""
    years = np.arange(1, periods + 1) / 4
    return np.maximum((1 - annual) ** years, 1 - total)


def tech_path(periods, growth, trend=TREND):
    """科技部门实际产出年增 growth，折算成相对趋势的水平。"""
    return ((1 + growth) / (1 + trend)) ** (np.arange(1, periods + 1) / 4)


def ratio_change(v25, v21):
    """占 GDP 比重的对数变化 (%)。"""
    return 100 * np.log(v25 / GDP25 / (v21 / GDP21))


# 指标: (数据, 允许误差)
DATA = {
    "房地产开发投资/GDP, 2025": (ratio_change(8.28, 14.76), 8),
    "土地出让收入/GDP, 2025": (ratio_change(4.15, 8.7), 10),
    "新房销售额/GDP, 2025": (ratio_change(8.39, 18.19), 10),
    "房贷余额/GDP, 2025 年末": (ratio_change(37.01, 38.32), 5),
    "居民消费/GDP, 2024": (100 * np.log(39.9 / 38.2), 2),
    "通胀(平减指数)较 2% 的偏离, 2024": (-2.8, 0.7),
    "通胀(平减指数)较 2% 的偏离, 2025": (-3.0, 0.7),
    "5 年期 LPR 变化, 2025 年末": (-1.15, 0.4),
}


def annual(series, year):
    """某年四个季度均值相对 2021 年的对数偏离 (%)。"""
    k = 4 * (year - 2022)
    return 100 * np.log(np.mean(series[k + 1:k + 5]) / series[0])


def model_moments(r):
    land = r["q"] * r["Ih"] - r["X"]
    debt = r["b"] / r["Y"]
    inflation = lambda y: 400 * np.log(np.mean(r["pi"][4 * (y - 2022) + 1:4 * (y - 2022) + 5]))
    values = [annual(r["X"] / r["Y"], 2025), annual(land / r["Y"], 2025),
              annual(r["q"] * r["Ih"] / r["Y"], 2025), 100 * np.log(debt[16] / debt[0]),
              annual(r["C"] / r["Y"], 2024), inflation(2024), inflation(2025),
              400 * np.log(r["R"][16] / r["R"][0])]
    return dict(zip(DATA, values))


NAMES = ["wealth_pref", "calvo", "phi_pi", "rho_r", "kappa_h", "rho_b"]
LOW = np.array([0.0, 0.80, 1.05, 0.80, 1.0, 0.85])
HIGH = np.array([0.04, 0.95, 2.50, 0.98, 20.0, 0.98])


def objective(u):
    params = ChinaParams(**dict(zip(NAMES, LOW + (HIGH - LOW) * u)))
    try:
        r = simulate(params, 16, house_price_path(16), tech_path(16, 0.10))
    except RuntimeError:
        return np.full(len(DATA), 50.0)
    m = model_moments(r)
    return np.array([(m[k] - d) / tol for k, (d, tol) in DATA.items()])


def main():
    start = np.array([0.25, 0.15, 0.4, 0.95, 0.25, 0.6])
    with Pool() as pool:
        def jac(u):
            h = np.where(u < 0.98, 0.01, -0.01)
            base, *moved = pool.map(objective, [u] + [u + d for d in np.diag(h)])
            return np.array([(f - base) / hi for f, hi in zip(moved, h)]).T

        fit = least_squares(objective, start, jac=jac, bounds=(0, 1), max_nfev=8)
    for name, value in zip(NAMES, LOW + (HIGH - LOW) * fit.x):
        print(f"{name:12} {value:.4f}")
    print("加权残差：", np.round(fit.fun, 2))


if __name__ == "__main__":
    main()

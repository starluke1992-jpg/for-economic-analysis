"""用 2022-2025 年数据拟合无法直接观测的参数；2026 年数据不参与，留作检验。

运行：python dsge/china_calibrate.py（不到 1 分钟）。结果已四舍五入写入 ChinaParams 和 TREND。
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

import china_data as data
from china_model import ChinaParams, simulate

TREND = 0.0505      # [拟合] 没有房地产下行、科技也只随大盘增长时的年增速
INFLATION_TARGET = 2.0
LPR_BASE = data.LPR_2021


def annual(series, year):
    """某年四个季度均值相对 2021 年的对数偏离 (%)。"""
    k = 4 * (year - 2022)
    return 100 * np.log(np.mean(series[k + 1:k + 5]) / series[0])


def growth(r, year, trend=TREND):
    """模型的 GDP 实际增速 (%)。"""
    before = annual(r["Y"], year - 1) if year > 2022 else 0.0
    return 100 * trend + annual(r["Y"], year) - before


def inflation(r, year):
    k = 4 * (year - 2022)
    return INFLATION_TARGET + 400 * np.log(np.mean(r["pi"][k + 1:k + 5]))


def rate_change(r, year):
    return 400 * np.log(r["R"][4 * (year - 2021)] / r["R"][0])


def year_end_ratio(r, name, year):
    k = 4 * (year - 2021)
    return 100 * np.log(r[name][k] / r["Y"][k] / (r[name][0] / r["Y"][0]))


def data_ratio(series, base, year):
    """数据中某项占名义 GDP 比重相对 2021 年的对数变化 (%)。"""
    k = year - 2022
    return 100 * np.log(series[k] / data.NOMINAL_GDP[k] / (base / data.NOMINAL_GDP_2021))


def backtest_paths(periods, trend=TREND):
    return {"q": data.house_price_path(periods), "X": data.investment_path(periods, trend),
            "YT": data.tech_path(periods, trend)}


NAMES = ["wealth_pref", "calvo", "rho_r", "rho_b", "trend"]
LOW = np.array([0.0, 0.75, 0.70, 0.80, 0.035])
HIGH = np.array([0.04, 0.95, 0.985, 0.985, 0.065])
FIT_YEARS = range(2022, 2026)


def objective(u):
    values = dict(zip(NAMES, LOW + (HIGH - LOW) * u))
    trend = values.pop("trend")
    try:
        r = simulate(ChinaParams(**values), 16, backtest_paths(16, trend), horizon=250)
    except (RuntimeError, AssertionError):
        return np.full(14, 50.0)
    gaps = [(np.mean([growth(r, y, trend) for y in FIT_YEARS]) - data.GDP_GROWTH[:4].mean()) / 0.1]
    gaps += [(annual(r["C"] / r["Y"], 2024)
              - 100 * np.log(data.CONSUMPTION_SHARE[2024] / data.CONSUMPTION_SHARE[2021])) / 2]
    for y in FIT_YEARS:
        k = y - 2022
        gaps += [(inflation(r, y) - data.DEFLATOR[k]) / 0.7,
                 (rate_change(r, y) - (data.LPR[k] - LPR_BASE)) / 0.3,
                 (year_end_ratio(r, "b", y) - data_ratio(data.MORTGAGE, data.MORTGAGE_2021, y)) / 4]
    return np.array(gaps)


def fit(start, pool_map=map):
    def jac(u):
        h = np.where(u < 0.98, 0.01, -0.01)
        base, *moved = pool_map(objective, [u] + [u + d for d in np.diag(h)])
        return np.array([(f - base) / hi for f, hi in zip(moved, h)]).T

    return least_squares(objective, start, jac=jac, bounds=(0, 1), max_nfev=10)


def main():
    with Pool() as pool:
        result = fit(np.array([0.6, 0.5, 0.95, 0.4, 0.45]), pool.map)
    for name, value in zip(NAMES, LOW + (HIGH - LOW) * result.x):
        print(f"{name:12} {value:.4f}")
    print("加权残差：", np.round(result.fun, 2))


if __name__ == "__main__":
    main()

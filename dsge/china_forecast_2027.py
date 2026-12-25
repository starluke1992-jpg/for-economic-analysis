"""2027 年中国经济的条件预测：用估计好的模型，给定房价、社零、出口、高技术的全年增速。

四个假设以“全年平均”的形式加在 2027 年的观测上，季度节奏由模型决定；区间同时包含参数和冲击的不确定性。

运行：python dsge/china_forecast_2027.py（约 30 秒；参数来自 china_posterior.npz，由 china_estimate.py 生成）
输出：china_2027.png、china_2027.csv
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import china_estimated as model
from china_quarterly_data import NAMES, QUARTERS, SD, Y, verified_only
from nk_three_equation import use_chinese_font

HERE = Path(__file__).parent
WEIGHTS = np.array([0.223, 0.243, 0.255, 0.279])        # 各季度占全年 GDP 的比重
LAST = QUARTERS.index("2026Q3") + 1                      # 数据完整的季度数；四季度的部分数据作为条件
FUTURE = ["2026Q4"] + [f"2027Q{k}" for k in range(1, 5)]
I = {n: j for j, n in enumerate(NAMES)}

BASE = "基准假设"
USER = dict(house=-3.0, retail=2.7, export=8.5, tech=12.0)
SCENARIOS = {
    BASE: USER,
    "高技术增长 15%": dict(USER, tech=15.0),
    "高技术只增长 10%": dict(USER, tech=10.0),
    "房价跌 6%": dict(USER, house=-6.0),
    "出口零增长": dict(USER, export=0.0),
    "社零只增长 1%": dict(USER, retail=1.0),
    "四项都偏弱": dict(house=-6.0, retail=1.0, export=0.0, tech=10.0),
}


def year_weights(name, start, periods):
    """全年增速对季度观测的权重；房价是环比，全年涨跌为四季之和。"""
    w = np.zeros((periods, len(NAMES)))
    w[start:start + 4, I[name]] = 1.0 if name == "house" else WEIGHTS
    return w


def year_conditions(values, start, periods):
    return [(year_weights(n, start, periods), v, 0.1) for n, v in values.items()]


def partial_quarter():
    """2026 年四季度已公布的月度数据。"""
    out = []
    for n, j in I.items():
        if np.isfinite(Y[LAST, j]):
            w = np.zeros((len(FUTURE), len(NAMES)))
            w[0, j] = 1
            out.append((w, Y[LAST, j], SD[LAST, j]))
    return out


def predict(theta):
    """一组参数下全部情景的条件均值与协方差。"""
    p, known = model.unpack(theta), partial_quarter()
    return [model.forecast(p, Y[:LAST], SD[:LAST], QUARTERS[:LAST], FUTURE,
                           known + year_conditions(s, 1, len(FUTURE))) for s in SCENARIOS.values()]


def combine(results, k):
    """把各组参数的预测合成总体均值和协方差。"""
    means = np.array([r[k][0].ravel() for r in results])
    return means.mean(axis=0), np.mean([r[k][1] for r in results], axis=0) + np.cov(means.T)


def annual(mean, cov, name):
    w = year_weights(name, 1, len(FUTURE)).ravel()
    return w @ mean, np.sqrt(w @ cov @ w)


def actual_year(year):
    """某年的实际值；缺少的季度不计入。"""
    k = QUARTERS.index(f"{year}Q1")
    block, out = Y[k:k + 4], {}
    for n, j in I.items():
        ok = np.isfinite(block[:, j])
        if ok.any():
            out[n] = block[ok, j].sum() if n == "house" else WEIGHTS[ok] @ block[ok, j] / WEIGHTS[ok].sum()
    return out


def backtest(year):
    """只用 year 之前的数据估计，再给定 year 的四项实际值，预测其余变量。"""
    n = QUARTERS.index(f"{year}Q1")
    theta, _ = model.find_mode(Y[:n], SD[:n], QUARTERS[:n])
    actual = actual_year(year)
    mean, cov = model.forecast(model.unpack(theta), Y[:n], SD[:n], QUARTERS[:n], [f"{year}Q{k}" for k in range(1, 5)],
                               year_conditions({v: actual[v] for v in USER}, 0, 4))
    out = {}
    for name in NAMES:
        w = year_weights(name, 0, 4).ravel()
        out[name] = (actual[name], w @ mean.ravel(), np.sqrt(w @ cov @ w))
    return out


def verified_check(_):
    """只用已核实的数据重新估计后的 2027 年 GDP 增速。"""
    y = verified_only()
    theta, _ = model.find_mode(y, SD, QUARTERS)
    mean, cov = model.forecast(model.unpack(theta), y[:LAST], SD[:LAST], QUARTERS[:LAST], FUTURE,
                               partial_quarter() + year_conditions(USER, 1, len(FUTURE)))
    return annual(mean.ravel(), cov, "gdp")[0]


LABELS = {"gdp": "GDP 实际增速", "deflator": "GDP 平减指数", "contrib_c": "消费拉动 (点)", "contrib_nx": "净出口拉动 (点)",
          "property": "房地产投资", "lpr": "5 年期 LPR", "retail": "社零", "export": "出口 (人民币)",
          "export_price": "出口价格", "tech": "高技术制造业", "house": "百城房价"}


def report(summary, checks, verified):
    print("一、回测：只用上年及以前的数据，给定当年房价、社零、出口、高技术，预测其余变量")
    for year, result in checks.items():
        print(f"  {year} 年  " + "  ".join(f"{LABELS[n]} 实际 {result[n][0]:.1f} 模型 {result[n][1]:.1f}±{result[n][2]:.1f}"
                                         for n in ("gdp", "deflator", "contrib_c", "contrib_nx", "property", "lpr")))
    mean, cov = summary[BASE]
    q4 = mean.reshape(len(FUTURE), -1)[0]
    print("\n二、2027 年预测（均值，80% 区间）")
    now = actual_year(2026)
    for n in ("gdp", "contrib_c", "contrib_nx", "deflator"):
        now[n] = WEIGHTS[:3] @ Y[LAST - 3:LAST, I[n]] + WEIGHTS[3] * q4[I[n]]
    for n in LABELS:
        m, s = annual(mean, cov, n)
        note = "（假设）" if n in USER else f"  [{m - 1.28 * s:.1f}, {m + 1.28 * s:.1f}]"
        print(f"  {LABELS[n]:<12} 2026: {now[n]:7.2f}   2027: {m:7.2f}{note}")
    path = mean.reshape(len(FUTURE), -1)
    for n in ("gdp", "deflator", "property", "retail", "export", "lpr"):
        print(f"  季度路径 {LABELS[n]:<10}", " ".join(f"{q} {v:.1f}" for q, v in zip(FUTURE, path[:, I[n]])))
    print(f"  只用已核实数据重新估计，2027 年 GDP {verified:.2f}%")
    print("\n三、情景（2027 年全年）")
    for name, (m, c) in summary.items():
        print(f"  {name:<12}", "  ".join(f"{LABELS[n]} {annual(m, c, n)[0]:.2f}" for n in ("gdp", "deflator", "contrib_c", "contrib_nx", "property")))
    return now


def save_csv(summary):
    with open(HERE / "china_2027.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "指标", "2027 年均值", "80% 区间下限", "80% 区间上限"] + FUTURE)
        for name, (mean, cov) in summary.items():
            path = mean.reshape(len(FUTURE), -1)
            for n in LABELS:
                m, s = annual(mean, cov, n)
                w.writerow([name, LABELS[n]] + [f"{v:.2f}" for v in (m, m - 1.28 * s, m + 1.28 * s, *path[:, I[n]])])


INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def style(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=20)
    ax.text(0, 1.03, unit, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5, labelcolor=MUTED)


def plot_fan(ax, name, title, unit, mean, cov):
    """历史 + 预测的季度路径，阴影为 50% 和 80% 区间。"""
    history = Y[:LAST, I[name]]
    path = mean.reshape(len(FUTURE), -1)[:, I[name]]
    sd = np.sqrt(np.diag(cov)).reshape(len(FUTURE), -1)[:, I[name]]
    x = 2022.125 + np.arange(LAST + len(FUTURE)) / 4
    fx, fy, fs = x[LAST - 1:], np.r_[history[-1], path], np.r_[0, sd]
    for z, alpha in ((1.28, 0.14), (0.67, 0.22)):
        ax.fill_between(fx, fy - z * fs, fy + z * fs, color=BLUE, alpha=alpha, lw=0)
    ax.plot(x[:LAST], history, color=INK, lw=2)
    ax.plot(fx, fy, color=BLUE, lw=2)
    style(ax, title, unit)
    m, _ = annual(mean, cov, name)
    ax.text(1, 1.03, f"2027 全年 {m:.1f}", transform=ax.transAxes, ha="right", fontsize=10.5, color=INK)
    ax.set_xticks(range(2022, 2028), [str(y) for y in range(2022, 2028)])
    ax.set_xlim(2022, 2028.05)


def plot(summary, now):
    mean, cov = summary[BASE]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.8))
    plot_fan(axes[0, 0], "gdp", "GDP 实际增速", "同比，%", mean, cov)
    plot_fan(axes[0, 1], "deflator", "GDP 平减指数", "同比，%", mean, cov)
    plot_fan(axes[0, 2], "property", "房地产开发投资", "名义同比，%", mean, cov)

    ax = axes[1, 0]
    style(ax, "GDP 增长靠什么拉动", "百分点")
    years = [2023, 2024, 2025, 2026, 2027]
    rows = [{n: actual_year(y)[n] for n in ("gdp", "contrib_c", "contrib_nx")} for y in years[:3]]
    rows += [now, {n: annual(mean, cov, n)[0] for n in ("gdp", "contrib_c", "contrib_nx")}]
    parts = {"消费": [r["contrib_c"] for r in rows],
             "投资": [r["gdp"] - r["contrib_c"] - r["contrib_nx"] for r in rows],
             "净出口": [r["contrib_nx"] for r in rows]}
    up, down = np.zeros(5), np.zeros(5)
    colors = {"消费": BLUE, "投资": ORANGE, "净出口": "#00b894"}
    for name, v in parts.items():
        v = np.array(v)
        ax.bar(range(5), v, 0.62, bottom=np.where(v >= 0, up, down), color=colors[name], ec="white", lw=1.5)
        for k in range(5):
            if abs(v[k]) >= 0.45:
                ax.text(k, (up if v[k] >= 0 else down)[k] + v[k] / 2, f"{v[k]:.1f}", ha="center", va="center", fontsize=9, color=INK)
        up, down = up + np.maximum(v, 0), down + np.minimum(v, 0)
    ax.axhline(0, color="#9c9c9c", lw=1)
    ax.set_xticks(range(5), ["2023", "2024", "2025", "2026", "2027\n预测"])
    ax.set_ylim(top=7.8)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], colors, ncol=3, frameon=False,
              fontsize=9.5, loc="upper right", labelcolor=INK, handlelength=1, columnspacing=1.2, borderaxespad=0)

    plot_fan(axes[1, 1], "export", "出口（全年为假设）", "人民币计价同比，%", mean, cov)

    ax = axes[1, 2]
    style(ax, "不同假设下的 2027 年 GDP 增速", "%，线段为 80% 区间")
    names = list(summary)[::-1]
    for k, name in enumerate(names):
        m, s = annual(*summary[name], "gdp")
        color = BLUE if name == BASE else "#8a8a8a"
        ax.plot([m - 1.28 * s, m + 1.28 * s], [k, k], color=color, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(m, k, "o", color=color, ms=9, mec="white", mew=1.5)
        ax.annotate(f"{m:.1f}", (m, k), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
        ax.text(-3.2, k, name, va="center", fontsize=10, color=INK)      # 标签放在图内左侧，不挤占版面
    ax.set_yticks([])
    ax.set_xticks(range(0, 8, 2))
    ax.set_xlim(-3.2, 7)
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=1)

    fig.suptitle("2027 年中国经济：房价跌 3%、社零增 2.7%、出口增 8.5%、高技术增 12%", fontsize=16, color=INK,
                 x=0.02, ha="left", y=0.985).set_in_layout(False)
    fig.legend(handles=[Line2D([], [], color=INK, lw=2.5, label="实际"), Line2D([], [], color=BLUE, lw=2.5, label="模型预测"),
                        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.3, label="50% 与 80% 区间")],
               loc="upper left", bbox_to_anchor=(0.012, 0.95), ncol=3, frameon=False, fontsize=11, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.905), h_pad=2.2, w_pad=2)
    fig.savefig(HERE / "china_2027.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    draws = np.load(HERE / "china_posterior.npz")["draws"]
    with Pool() as pool:
        tests = {year: pool.apply_async(backtest, (year,)) for year in (2025, 2026)}
        verified = pool.apply_async(verified_check, (None,))
        results = pool.map(predict, draws, chunksize=10)
        checks, verified = {y: t.get() for y, t in tests.items()}, verified.get()
    summary = {name: combine(results, k) for k, name in enumerate(SCENARIOS)}
    use_chinese_font()
    now = report(summary, checks, verified)
    save_csv(summary)
    plot(summary, now)
    print(f"\n图和表已保存到 {HERE}")


if __name__ == "__main__":
    main()

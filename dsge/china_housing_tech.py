"""中国 DSGE 模型的回测与情景预测 (2022-2030)。

2022-2026 年使用实际的房价、房地产投资和科技增速作为输入；2027 年房价按预期再跌 3%，之后走平。

运行：python dsge/china_housing_tech.py（约 10 秒）
输出：china_backtest.png（模型与数据对照）、china_scenarios.png（情景）、china_scenarios.csv
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import china_data as data
from china_calibrate import (LPR_BASE, TREND, annual, backtest_paths, data_ratio, growth,
                             inflation, rate_change, year_end_ratio)
from china_model import ChinaParams, simulate
from nk_three_equation import use_chinese_font

HERE = Path(__file__).parent
YEARS = range(2022, 2031)
PERIODS = 4 * len(YEARS)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

BASE, NO_TECH, OLD = "基准：百城房价", "没有科技额外增长", "原设定：房价跌 38%"
PRICE_ONLY, NO_HOUSING = "只有房价下跌", "没有房地产下行"
FAST_TECH = "2027 年起科技年增 20%"
FLAT, DEEPER = "2027 年房价不再下跌", "2027 年房价再跌 6%"
COLORS = {BASE: "#257de0", NO_TECH: "#f47230", OLD: "#00b894"}


def scenario_paths():
    base = backtest_paths(PERIODS)
    old = np.maximum(0.87 ** (np.arange(1, PERIODS + 1) / 4), 0.62)
    return {
        BASE: base,
        NO_TECH: {k: base[k] for k in ("q", "X")},
        PRICE_ONLY: {"q": base["q"]},
        NO_HOUSING: {"YT": base["YT"]},
        FAST_TECH: dict(base, YT=data.tech_path(PERIODS, TREND, later=0.20)),
        FLAT: dict(base, q=data.house_price_path(PERIODS, next_year=0.0)),
        DEEPER: dict(base, q=data.house_price_path(PERIODS, next_year=-6.0)),
        # 最初的设定：房地产投资不设目标，完全由房价决定
        OLD: {"q": old, "YT": base["YT"]},
    }


def run(paths):
    return simulate(ChinaParams(), PERIODS, paths)


def level(r, v, year):
    """年均水平偏离趋势 (%)。"""
    return 100 * (np.exp(annual(r[v], year) / 100) - 1)


def with_extras(r):
    r = dict(r, I=r["IT"] + r["IN"], sales=r["q"] * r["Ih"])
    r["land"] = r["f"] * r["sales"] - r["X"]
    r["tech"] = 100 * r["pT"] * r["YT"] / (r["mc"] * r["Y"])
    r["debt"] = r["b"] / r["Y"] * (100 * data.MORTGAGE_2021 / data.NOMINAL_GDP_2021)
    return r


def backtest_table(r):
    """{指标: (数据, 模型)}，每项为 2022-2026 年的 5 个数。"""
    percent = lambda logs: 100 * (np.exp(np.array(logs) / 100) - 1)
    share = lambda v: percent([annual(r[v] / r["Y"], y) for y in data.YEARS])
    sales = data.HOME_SALES_2021 * np.cumprod(1 + data.HOME_SALES / 100)
    ratio = lambda s, base: percent([data_ratio(s, base, y) for y in data.YEARS])
    debt = percent([year_end_ratio(r, "b", y) for y in data.YEARS])
    return {
        "GDP 实际增速 (%)": (data.GDP_GROWTH, [growth(r, y) for y in data.YEARS]),
        "GDP 平减指数 (%)": (data.DEFLATOR, [inflation(r, y) for y in data.YEARS]),
        "5 年期 LPR，较 2021 年 (百分点)": (data.LPR - LPR_BASE, [rate_change(r, y) for y in data.YEARS]),
        "房贷余额 / GDP，较 2021 年 (%)": (ratio(data.MORTGAGE, data.MORTGAGE_2021), debt),
        "土地收入 / GDP，较 2021 年 (%)": (ratio(data.LAND, data.LAND_2021), share("land")),
        "新房销售额 / GDP，较 2021 年 (%)": (ratio(sales, data.HOME_SALES_2021), share("sales")),
    }


def style(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=20)
    ax.text(0, 1.03, unit, transform=ax.transAxes, fontsize=9.5, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5, labelcolor=MUTED, labelbottom=True)


def plot_backtest(table):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4))
    for ax, (name, (actual, model)) in zip(axes.flat, table.items()):
        title, unit = name.rsplit(" (", 1)
        title, _, note = title.partition("，")
        style(ax, title, (note + "，" if note else "") + unit.rstrip(")"))
        ax.axvspan(2025.5, 2026.4, color="#f3f3f3", lw=0, zorder=0)
        for values, color in ((actual, INK), (model, "#257de0")):
            ax.plot(data.YEARS, values, "-o", color=color, lw=2, ms=8, mec="white", mew=1.5, zorder=3)
        gap = np.ptp(ax.get_ylim()) * 0.09
        ends = {"数据": actual[-1], "模型": model[-1]}
        middle = np.mean(list(ends.values()))
        for label, y in ends.items():
            side = 1 if y >= max(ends.values()) else -1
            y_text = middle + side * max(abs(y - middle), gap / 2)
            digits = 1 if abs(y) < 10 else 0
            ax.annotate(f"{label} {y:.{digits}f}", (2026, y_text), xytext=(9, 0), va="center",
                        textcoords="offset points", fontsize=10, color=INK)
        ax.set_xlim(2021.7, 2027.3)
        ax.set_xticks(data.YEARS)
    fig.suptitle("模型回测：用 2022–2025 年拟合，2026 年为样本外检验", fontsize=16, color=INK,
                 x=0.02, ha="left", y=0.985).set_in_layout(False)
    fig.legend(handles=[Line2D([], [], color=c, lw=2.5, marker="o", ms=7, label=n)
                        for n, c in (("数据", INK), ("模型", "#257de0"))]
               + [plt.Rectangle((0, 0), 1, 1, color="#ececec", label="未参与拟合的年份")],
               loc="upper left", bbox_to_anchor=(0.012, 0.945), ncol=3, frameon=False,
               fontsize=11, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=2.2, w_pad=2)
    fig.savefig(HERE / "china_backtest.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_scenarios(results):
    time = 2021.875 + np.arange(PERIODS + 1) / 4    # 每季度画在季中，起点为 2021 年四季度
    pct = lambda v: lambda r: 100 * (r[v] / r[v][0] - 1)
    panels = [
        ("房价", "2021 年末 = 100", lambda r: 100 * r["q"]),
        ("房地产投资", "偏离趋势，%", pct("X")),
        ("科技占 GDP 比重", "%", lambda r: r["tech"]),
        ("GDP", "偏离趋势，%", pct("Y")),
        ("居民消费", "偏离趋势，%", pct("C")),
        ("企业投资", "偏离趋势，%", pct("I")),
        ("通胀", "年化，%", lambda r: 2 + 400 * np.log(r["pi"])),
        ("政策利率", "较 2021 年，年化百分点", lambda r: 400 * np.log(r["R"] / r["R"][0])),
        ("房贷余额 / 年 GDP", "%", lambda r: r["debt"]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5), sharex=True)
    for ax, (title, unit, value) in zip(axes.flat, panels):
        series = {name: value(results[name]) for name in COLORS}
        ax.axvspan(2027, 2031.6, color="#f3f3f3", lw=0, zorder=0)
        for name, y in reversed(series.items()):
            ax.plot(time, y, lw=2, color=COLORS[name], solid_capstyle="round", zorder=3)
        if min(map(np.min, series.values())) < 0:
            ax.axhline(0, color="#9c9c9c", lw=1, zorder=1)
        # 末端数值；相同的只标一次，太近时上下错开
        lo, hi = ax.get_ylim()
        text = lambda e: f"{e:.1f}" if abs(e) < 10 else f"{e:.0f}"
        ends = sorted({text(s[-1]): s[-1] for s in series.values()}.values())
        spots, gap = [], 0.085 * (hi - lo)
        for e in ends:
            spots.append(max(e, spots[-1] + gap) if spots else e)
        shift = (sum(ends) - sum(spots)) / len(ends)
        for e, s in zip(ends, spots):
            ax.annotate(text(e), (time[-1], s + shift), xytext=(5, 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=INK)
        style(ax, title, unit)
        ax.set_xticks([2022, 2024, 2026, 2028, 2030])
        ax.set_xlim(2021.7, 2031.6)
    fig.suptitle("中国 DSGE 情景：百城实际房价，2027 年再跌 3%", fontsize=16, color=INK,
                 x=0.02, ha="left", y=0.985).set_in_layout(False)
    fig.legend(handles=[Line2D([], [], color=c, lw=2.5, label=n) for n, c in COLORS.items()]
               + [plt.Rectangle((0, 0), 1, 1, color="#ececec", label="预测期")],
               loc="upper left", bbox_to_anchor=(0.012, 0.955), ncol=4, frameon=False,
               fontsize=11, labelcolor=INK, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=2.2, w_pad=2)
    fig.savefig(HERE / "china_scenarios.png", dpi=170, facecolor="white")
    plt.close(fig)


def write_csv(results):
    with open(HERE / "china_scenarios.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "年份", "年末房价(2021=100)", "GDP 实际增速(%)", "GDP 偏离趋势(%)", "居民消费偏离趋势(%)",
                    "企业投资偏离趋势(%)", "房地产投资偏离趋势(%)", "通胀(%)", "利率较 2021 年(百分点)",
                    "科技占 GDP 比重(%)", "房贷余额/年 GDP(%)"])
        for name, r in results.items():
            for y in YEARS:
                end = 4 * (y - 2021)
                row = [100 * r["q"][end], growth(r, y), *(level(r, v, y) for v in ("Y", "C", "I", "X")),
                       inflation(r, y), rate_change(r, y), np.mean(r["tech"][end - 3:end + 1]), r["debt"][end]]
                w.writerow([name, y] + [f"{v:.2f}" for v in row])


def report(results):
    base = results[BASE]
    print("一、回测（2022-2025 年参与拟合，2026 年为样本外）")
    for name, (actual, model) in backtest_table(base).items():
        print(f"  {name}\n    数据 " + "".join(f"{v:8.1f}" for v in actual)
              + "\n    模型 " + "".join(f"{v:8.1f}" for v in model))
    actual, model = map(np.array, backtest_table(base)["GDP 实际增速 (%)"])
    rmse = lambda e: np.sqrt(np.mean(e ** 2))
    print(f"  GDP 增速误差 (RMSE): 模型 {rmse(model[:4] - actual[:4]):.2f}，"
          f"恒定均值 {rmse(actual[:4] - actual[:4].mean()):.2f}；"
          f"2026 年: 模型 {model[4] - actual[4]:+.1f}，恒定均值 {actual[:4].mean() - actual[4]:+.1f}")
    header = "  " + "".join(f"{y:7}" for y in YEARS)
    for title, f in (("二、年末房价 (2021=100)", lambda r, y: 100 * r["q"][4 * (y - 2021)]),
                     ("三、GDP 水平偏离趋势 (%)", lambda r, y: level(r, "Y", y)),
                     (f"四、GDP 实际增速 (%)，趋势 {100 * TREND:.2f}%", growth),
                     ("五、通胀 (%)", inflation)):
        print(f"\n{title}\n{header}")
        for name, r in results.items():
            print("  " + "".join(f"{f(r, y):7.1f}" for y in YEARS) + f"   {name}")
    print(f"\n六、基准情景 GDP 偏离的来源（百分点）\n{header}")
    y_dev = lambda n, y: annual(results[n]["Y"], y)
    for label, f in (("房价下跌", lambda y: y_dev(PRICE_ONLY, y)),
                     ("房企收缩", lambda y: y_dev(NO_TECH, y) - y_dev(PRICE_ONLY, y)),
                     ("科技", lambda y: y_dev(BASE, y) - y_dev(NO_TECH, y))):
        print("  " + "".join(f"{f(y):7.1f}" for y in YEARS) + f"   {label}")
    x = [annual(results[n]["X"], 2025) for n in (PRICE_ONLY, BASE)]
    print(f"\n房价下跌单独解释 2025 年房地产投资下滑的 {100 * x[0] / x[1]:.0f}%")
    print("借款约束始终有效：", all(r["mu"].min() > 0 for r in results.values()))


def main():
    paths = scenario_paths()
    with Pool() as pool:
        results = dict(zip(paths, map(with_extras, pool.map(run, paths.values(), chunksize=1))))
    use_chinese_font()
    report(results)
    write_csv(results)
    plot_backtest(backtest_table(results[BASE]))
    plot_scenarios(results)
    print(f"\n图和表已保存到 {HERE}")


if __name__ == "__main__":
    main()

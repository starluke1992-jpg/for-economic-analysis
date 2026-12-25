"""中国情景模拟：房价从 2022 年起每年跌 13%、累计跌 38%，同时科技部门扩张。

运行：python dsge/china_housing_tech.py（约半分钟）
输出：china_scenarios.png（图）、china_scenarios.csv（年度结果）
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from china_calibrate import DATA, TREND, annual, house_price_path, model_moments, tech_path
from china_model import ChinaParams, simulate
from nk_three_equation import use_chinese_font

HERE = Path(__file__).parent
YEARS = range(2022, 2031)
PERIODS = 4 * len(YEARS)

# 名称: (房价是否下跌, 科技年增速或 None, 参数改动)
SCENARIOS = {
    "只有房价下跌": (True, None, {}),
    "房价下跌 + 科技年增 10%": (True, 0.10, {}),
    "房价下跌 + 科技年增 20%": (True, 0.20, {}),
    "只有科技年增 10%": (False, 0.10, {}),
    "只有科技年增 20%": (False, 0.20, {}),
    "房价下跌 + 科技年增 15%": (True, 0.15, {}),
    "房价下跌 + 科技年增 25%": (True, 0.25, {}),
    # 稳健性检验
    "[科技占比 14%] 只有房价下跌": (True, None, {"tech_share": 0.14}),
    "[科技占比 14%] 科技年增 10%": (True, 0.10, {"tech_share": 0.14}),
    "[科技占比 14%] 科技年增 20%": (True, 0.20, {"tech_share": 0.14}),
    "[价格更粘] 只有房价下跌": (True, None, {"calvo": 0.90}),
    "[价格更粘] 科技年增 10%": (True, 0.10, {"calvo": 0.90}),
    "[价格更粘] 科技年增 20%": (True, 0.20, {"calvo": 0.90}),
}
MAIN = list(SCENARIOS)[:3]
COLORS = dict(zip(MAIN, ("#257de0", "#f47230", "#00b894")))


def run(name):
    housing, growth, changes = SCENARIOS[name]
    return simulate(ChinaParams(**changes), PERIODS,
                    q_path=house_price_path(PERIODS) if housing else None,
                    yt_path=tech_path(PERIODS, growth) if growth else None)


def pct(r, v):
    return 100 * (r[v] / r[v][0] - 1)


def tech_share(r):
    return 100 * r["pT"] * r["YT"] / (r["mc"] * r["Y"])


def growth_effect(r, year):
    """对当年 GDP 增速的影响（百分点）。"""
    return annual(r["Y"], year) - (annual(r["Y"], year - 1) if year > 2022 else 0.0)


def write_csv(results):
    with open(HERE / "china_scenarios.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["情景", "年份", "GDP 偏离趋势(%)", "对 GDP 增速的影响(百分点)", "居民消费偏离趋势(%)",
                    "企业投资偏离趋势(%)", "房地产投资偏离趋势(%)", "通胀偏离目标(百分点)",
                    "科技占 GDP 比重(%)", "年末房价(2021=100)"])
        for name, r in results.items():
            r = dict(r, I=r["IT"] + r["IN"])
            for y in YEARS:
                k = 4 * (y - 2022)
                level = [100 * (np.exp(annual(r[v], y) / 100) - 1) for v in ("Y", "C", "I", "X")]
                row = [level[0], growth_effect(r, y), *level[1:],
                       400 * np.log(np.mean(r["pi"][k + 1:k + 5])),
                       np.mean(tech_share(r)[k + 1:k + 5]), 100 * r["q"][k + 4]]
                w.writerow([name, y] + [f"{v:.2f}" for v in row])


def plot(results):
    use_chinese_font()
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    time = 2021.875 + np.arange(PERIODS + 1) / 4    # 每季度画在季中，起点为 2021 年四季度
    panels = [
        ("房价", "2021 年末 = 100", lambda r: 100 * r["q"]),
        ("科技部门产出", "偏离趋势，%", lambda r: pct(r, "YT")),
        ("科技占 GDP 比重", "%", tech_share),
        ("GDP", "偏离趋势，%", lambda r: pct(r, "Y")),
        ("居民消费", "偏离趋势，%", lambda r: pct(r, "C")),
        ("房地产投资", "偏离趋势，%", lambda r: pct(r, "X")),
        ("企业投资", "偏离趋势，%", lambda r: pct(dict(r, I=r["IT"] + r["IN"]), "I")),
        ("通胀", "偏离目标，年化百分点", lambda r: 400 * np.log(r["pi"])),
        ("政策利率", "较 2021 年，年化百分点", lambda r: 400 * np.log(r["R"] / r["R"][0])),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12.5, 10.5), sharex=True)
    for ax, (title, unit, value) in zip(axes.flat, panels):
        series = {name: value(results[name]) for name in MAIN}
        same = np.ptp([s for s in series.values()], axis=0).max() < 1e-6
        for name, y in series.items():
            ax.plot(time, y, lw=2, color=ink if same else COLORS[name], solid_capstyle="round", zorder=3)
            if same:
                break
        if title not in ("房价", "科技占 GDP 比重"):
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
                        textcoords="offset points", va="center", fontsize=9.5, color=ink)
        ax.set_title(f"{title}", loc="left", fontsize=12.5, color=ink, pad=20)
        ax.text(0, 1.03, unit, transform=ax.transAxes, fontsize=9.5, color=muted)
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5, labelcolor=muted, labelbottom=True)
        ax.set_xticks([2022, 2024, 2026, 2028, 2030])
        ax.set_xlim(2021.7, 2031.6)
    fig.suptitle("房价累计下跌 38% 与科技扩张：中国 DSGE 情景模拟", fontsize=16, color=ink, x=0.02, ha="left", y=0.985)
    fig.legend(handles=[Line2D([], [], color=COLORS[n], lw=2.5, label=n) for n in MAIN],
               loc="upper left", bbox_to_anchor=(0.012, 0.955), ncol=3, frameon=False,
               fontsize=11, labelcolor=ink, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=2.2, w_pad=2)
    fig.savefig(HERE / "china_scenarios.png", dpi=170, facecolor="white")
    plt.close(fig)


def report(results):
    print("一、模型与数据对照（“房价下跌 + 科技年增 10%”情景）")
    for key, value in model_moments(results[MAIN[1]]).items():
        print(f"  {key}: 数据 {DATA[key][0]:6.1f}   模型 {value:6.1f}")
    for title, f in (("二、GDP 水平偏离趋势 (%)", lambda r, y: annual(r["Y"], y)),
                     ("三、对当年 GDP 增速的影响 (百分点)", growth_effect)):
        print(f"\n{title}\n  " + "".join(f"{y:7}" for y in YEARS))
        for name, r in results.items():
            print("  " + "".join(f"{f(r, y):7.1f}" for y in YEARS) + f"   {name}")
    print("\n四、2025 年 GDP 偏离的支出分解（占趋势 GDP 的百分点）")
    for name in MAIN:
        r = dict(results[name], I=results[name]["IT"] + results[name]["IN"])
        parts = {label: 100 * (np.mean(r[v][13:17]) - r[v][0])
                 for label, v in (("消费", "C"), ("企业投资", "I"), ("房地产投资", "X"), ("政府支出", "G"))}
        print(f"  {name}: " + "  ".join(f"{k} {v:+.1f}" for k, v in parts.items())
              + f"  合计 {sum(parts.values()):+.1f}")
    print("\n五、科技名义占比 (%)，2021 / 2025 / 2030 年末")
    for name in MAIN:
        s = tech_share(results[name])
        print(f"  {name}: {s[0]:.1f} / {s[16]:.1f} / {s[36]:.1f}")
    rates = np.array([10, 15, 20, 25])
    names = [f"房价下跌 + 科技年增 {g}%" for g in rates]
    print("\n六、使 GDP 回到趋势水平所需的科技年增速（插值）")
    for y in (2025, 2027, 2030):
        gap = np.array([annual(results[n]["Y"], y) for n in names])
        text = (f"{np.interp(0, gap, rates):.0f}%" if gap[0] < 0 < gap[-1]
                else "低于 10%" if gap[0] >= 0 else "高于 25%")
        print(f"  到 {y} 年: {text}")
    base = results[MAIN[1]]
    avg = 100 * TREND + annual(base["Y"], 2025) / 4
    print(f"\n趋势增速 {100 * TREND:.1f}% 时，科技 10% 情景 2022-2025 年均增速 {avg:.1f}%")
    print("借款约束始终有效：", all(r["mu"].min() > 0 for r in results.values()))


def main():
    with Pool() as pool:
        results = dict(zip(SCENARIOS, pool.map(run, SCENARIOS, chunksize=1)))
    report(results)
    write_csv(results)
    plot(results)
    print(f"\n图和表已保存到 {HERE}")


if __name__ == "__main__":
    main()

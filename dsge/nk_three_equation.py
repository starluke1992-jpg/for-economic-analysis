"""三方程新凯恩斯 (New Keynesian) DSGE 模型：求解并绘制脉冲响应图。

模型（所有变量为对稳态的偏离，一期 = 一个季度）
    IS 曲线       x_t  = E_t[x_{t+1}] - (1/σ)(i_t - E_t[π_{t+1}] - rn_t)
    菲利普斯曲线  π_t  = β E_t[π_{t+1}] + κ x_t + u_t
    泰勒规则      i_t  = φ_π π_t + φ_x x_t + v_t
    外生冲击      s_t  = ρ_s s_{t-1} + ε_t,   s ∈ {v, rn, u}

运行：python dsge/nk_three_equation.py
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
from scipy.linalg import ordqz

OUTPUT = Path(__file__).with_name("irf.png")
HORIZON = 12        # 脉冲响应的期数（季度）
SHOCK_SIZE = 0.25   # 冲击大小：季度 0.25 个百分点，即年化 1 个百分点


@dataclass
class Params:
    """基准校准取自 Galí (2015) 第 3 章；ρ_rn、ρ_u 为示例取值。"""

    beta: float = 0.99      # 贴现因子
    sigma: float = 1.0      # 跨期替代弹性的倒数
    varphi: float = 5.0     # Frisch 劳动供给弹性的倒数
    alpha: float = 0.25     # 1 - 劳动产出弹性
    epsilon: float = 9.0    # 商品间替代弹性
    theta: float = 0.75     # Calvo 粘性：每季度不能调价的企业比例
    phi_pi: float = 1.5     # 泰勒规则对通胀的反应
    phi_x: float = 0.125    # 泰勒规则对产出缺口的反应（年化 0.5 / 4）
    rho_v: float = 0.5      # 货币政策冲击的持续性
    rho_rn: float = 0.8     # 自然利率冲击的持续性
    rho_u: float = 0.5      # 成本推动冲击的持续性

    @property
    def kappa(self) -> float:
        """菲利普斯曲线斜率，由深层参数推出：价格越粘 (θ 越大)，κ 越小。"""
        scale = (1 - self.alpha) / (1 - self.alpha + self.alpha * self.epsilon)
        lam = (1 - self.theta) * (1 - self.beta * self.theta) / self.theta * scale
        return lam * (self.sigma + (self.varphi + self.alpha) / (1 - self.alpha))


def build_system(p: Params):
    """把模型写成 A·E_t[y_{t+1}] = B·y_t，其中 y = (v, rn, u, x, π)。

    前三个是前定变量（冲击），后两个是跳跃变量。利率已用泰勒规则代入消去。
    """
    A = np.zeros((5, 5))
    B = np.zeros((5, 5))
    # 三个 AR(1) 冲击
    A[:3, :3] = np.eye(3)
    B[:3, :3] = np.diag([p.rho_v, p.rho_rn, p.rho_u])
    # IS：σE[x'] + E[π'] = (σ + φ_x)x + φ_π π + v - rn
    A[3] = [0, 0, 0, p.sigma, 1]
    B[3] = [1, -1, 0, p.sigma + p.phi_x, p.phi_pi]
    # 菲利普斯曲线：βE[π'] = π - κx - u
    A[4] = [0, 0, 0, 0, p.beta]
    B[4] = [0, 0, -1, -p.kappa, 1]
    return A, B


def solve(A, B, n_states):
    """用广义 Schur (QZ) 分解求理性预期解，并检验 Blanchard-Kahn 条件。

    返回 G、P，使得  跳跃变量_t = G·状态_t，  状态_{t+1} = P·状态_t + ε_{t+1}。
    """
    S, T, a, b, _, Z = ordqz(B, A, sort="iuc", output="complex")
    n_stable = int(np.sum(np.abs(a) < np.abs(b)))
    if n_stable > n_states:
        raise ValueError("均衡不唯一：稳定根过多（常见原因是违反泰勒原理，φ_π 太小）")
    if n_stable < n_states:
        raise ValueError("不存在稳定的均衡解：稳定根过少")

    k = n_states
    Z11_inv = np.linalg.inv(Z[:k, :k])
    G = (Z[k:, :k] @ Z11_inv).real
    P = (Z[:k, :k] @ np.linalg.solve(T[:k, :k], S[:k, :k]) @ Z11_inv).real
    return G, P


def impulse_response(p: Params, shock: int, size=SHOCK_SIZE, horizon=HORIZON):
    """第 0 期发生一次冲击后各变量的路径。通胀与利率已年化（×4）。"""
    G, P = solve(*build_system(p), n_states=3)
    s = np.zeros((horizon + 1, 3))
    s[0, shock] = size
    for t in range(horizon):
        s[t + 1] = P @ s[t]
    x, pi = (s @ G.T).T
    i = p.phi_pi * pi + p.phi_x * x + s[:, 0]
    expected_pi = s @ P.T @ G[1]        # E_t[π_{t+1}]
    return {"x": x, "pi": 4 * pi, "i": 4 * i, "r": 4 * (i - expected_pi)}


SHOCKS = [
    ("货币政策冲击", "意外加息 v ↑"),
    ("需求冲击", "自然利率 rn ↑"),
    ("成本推动冲击", "企业成本 u ↑"),
]
VARIABLES = [
    ("x", "产出缺口", "%"),
    ("pi", "通胀", "年化百分点"),
    ("i", "名义利率", "年化百分点"),
    ("r", "实际利率", "年化百分点"),
]


def use_chinese_font():
    candidates = ["PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC",
                  "Source Han Sans SC", "WenQuanYi Zen Hei", "SimHei", "Heiti TC"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    found = [name for name in candidates if name in installed]
    if not found:
        print("提示：未找到中文字体，图中的中文可能显示为方框。")
    plt.rcParams["font.family"] = found + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def plot(responses, path=OUTPUT):
    use_chinese_font()
    ink, muted, grid, line = "#191919", "#666666", "#e6e6e6", "#257de0"
    quarters = np.arange(HORIZON + 1)

    fig, axes = plt.subplots(len(VARIABLES), len(SHOCKS), figsize=(10.5, 9.5),
                             sharex=True, sharey="row")
    for col, (name, detail) in enumerate(SHOCKS):
        axes[0, col].set_title(f"{name}\n{detail}", fontsize=12, color=ink, pad=12)
        axes[-1, col].set_xlabel("冲击后的季度数", fontsize=10, color=muted)
        for row, (key, label, unit) in enumerate(VARIABLES):
            ax = axes[row, col]
            y = responses[col][key]
            ax.axhline(0, color="#9c9c9c", lw=1, zorder=1)
            ax.plot(quarters, y, color=line, lw=2, solid_capstyle="round", zorder=3)
            ax.plot(0, y[0], "o", ms=8, color=line, mec="white", mew=1.5,
                    zorder=4, clip_on=False)
            ax.annotate(f"{y[0]:+.2f}", (0, y[0]),
                        xytext=(9, 5 if y[0] > 0 else -5),
                        textcoords="offset points", va="center",
                        fontsize=10, color=ink, zorder=2,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1))
            ax.grid(axis="y", color=grid, lw=1)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, labelcolor=muted)
            ax.set_xticks(range(0, HORIZON + 1, 4))
            ax.yaxis.set_major_locator(MultipleLocator(0.2 if key == "x" else 0.5))
            ax.margins(y=0.12)
            if col == 0:
                ax.set_ylabel(f"{label}\n({unit})", fontsize=11, color=ink)
    fig.align_ylabels(axes[:, 0])
    fig.suptitle("三方程新凯恩斯模型的脉冲响应", fontsize=16, color=ink, y=0.985)
    fig.text(0.5, 0.932, "每个冲击的初始规模均为年化 1 个百分点；标注的数字为冲击当期的反应",
             ha="center", fontsize=10, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.2, w_pad=1.8)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    p = Params()
    responses = [impulse_response(p, k) for k in range(len(SHOCKS))]

    print(f"κ = {p.kappa:.4f}，Blanchard-Kahn 条件满足，均衡唯一\n")
    print("冲击当期 (t=0) 的反应：")
    for (name, _), r in zip(SHOCKS, responses):
        values = "  ".join(f"{label} {r[key][0]:+.3f}" for key, label, _ in VARIABLES)
        print(f"  {name}: {values}")

    plot(responses)
    print(f"\n图已保存到 {OUTPUT}")


if __name__ == "__main__":
    main()

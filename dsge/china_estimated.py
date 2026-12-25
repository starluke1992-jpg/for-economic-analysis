"""中国开放经济 DSGE 模型：线性化、理性预期，用季度数据做贝叶斯估计。

相对 china_model.py 的变化：加入出口、进口和出口价格；参数由数据估计；
给定房价、社零、出口、高技术的未来路径，可以求其余变量的条件预测。
所有变量是相对平衡增长路径的偏离，单位为 %（季度）。
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from china_quarterly_data import NAMES, property_scale

VARS = ("c cs i x g ex m y k tq n w mc pi p r q hs yT zc zi zx dzx zq dex zm zp da a dT T pxr covid wedge").split()
SHOCKS = "zc zi zx zq g ex m p a T px r covid wedge".split()
LAGGED = "y c g x ex m p pxr yT wedge q".split()     # 计算同比需要 4 期滞后的水平变量
V = {v: j for j, v in enumerate(VARS)}
N, NL = len(VARS), len(LAGGED)
NS = N + 4 * NL

# --- 固定参数 ---
SHARE = dict(c=0.40, g=0.165, i=0.37, x=0.04, ex=0.205, m=0.18)      # 占 GDP
IMPORT = dict(c=0.10, i=0.20, x=0.10)                                # 每单位需求的进口含量；出口的由数据估计
BETA, DELTA, ALPHA, PHI = 0.995, 0.025, 0.45, 1.0
XI, DELTA_H, TECH = 0.55, 0.01, 0.05                                 # 开发投资弹性、住房折旧、高技术制造业占 GDP

# 估计参数：名称 -> (先验均值, 先验标准差, 下限, 上限)
PRIOR = {
    "habit": (0.6, 0.1, 0.0, 0.95), "htm": (0.35, 0.08, 0.05, 0.8), "wealth": (0.05, 0.03, 0.0, 0.3),
    "kappa_i": (4.0, 1.5, 0.5, 15), "kappa_x": (4.0, 2.0, 0.3, 20), "slope": (0.03, 0.015, 0.002, 0.2),
    "index": (0.4, 0.15, 0.0, 0.95), "pass_px": (0.10, 0.05, 0.0, 0.5), "rho_w": (0.8, 0.08, 0.2, 0.98),
    "rho_r": (0.88, 0.05, 0.4, 0.99), "phi_pi": (1.6, 0.2, 1.05, 3.0), "phi_dy": (0.3, 0.1, 0.0, 1.0),
    "tech_ex": (0.4, 0.15, 0.0, 1.0), "tech_y": (0.5, 0.25, 0.0, 2.0), "import_ex": (0.32, 0.08, 0.0, 0.9), "land_g": (0.05, 0.03, 0.0, 0.3),
    "tech_tfp": (0.33, 0.12, 0.0, 1.0),     # 高技术增长中来自生产率的比例，其余是从其他行业转移的资本和劳动
    "rho_c": (0.9, 0.05, 0.0, 0.99), "rho_i": (0.75, 0.1, 0.0, 0.97), "rho_ex": (0.4, 0.15, 0.0, 0.95),
    "rho_T": (0.5, 0.15, 0.0, 0.95), "rho_m": (0.8, 0.1, 0.0, 0.98), "rho_g": (0.85, 0.08, 0.0, 0.98),
    "rho_x": (0.8, 0.1, 0.0, 0.97),
    "growth": (4.8, 0.4, 3.0, 7.0), "slowdown": (0.15, 0.05, 0.0, 0.5), "inflation": (1.0, 0.5, -1.0, 3.0), "rate": (4.0, 0.4, 2.0, 6.0),
    "c_retail": (-1.0, 1.0, -6, 4), "c_export": (0.0, 1.5, -6, 6), "c_tech": (4.0, 1.5, -3, 10),
    "c_house": (0.0, 1.0, -5, 5),
    "s_zc": (0.6, 0.4, 0.02, 8), "s_zi": (2.0, 1.2, 0.05, 20), "s_zx": (3.0, 2.0, 0.1, 60),
    "s_zq": (3.0, 1.5, 0.05, 30), "s_g": (0.8, 0.4, 0.02, 6), "s_ex": (2.0, 1.0, 0.1, 10),
    "s_m": (2.0, 1.0, 0.1, 10), "s_p": (0.2, 0.1, 0.01, 2), "s_a": (0.4, 0.2, 0.02, 4),
    "s_T": (1.0, 0.5, 0.05, 6), "s_px": (1.5, 0.7, 0.1, 8), "s_r": (0.05, 0.025, 0.005, 0.4),
    "s_covid": (2.5, 1.0, 0.1, 10), "s_wedge": (0.6, 0.3, 0.05, 5),
}
KEYS = list(PRIOR)
MEAN, SPREAD, LOWER, UPPER = np.array(list(PRIOR.values())).T
COVID = {"2022Q1", "2022Q2", "2022Q3", "2022Q4", "2023Q1", "2023Q2"}      # 疫情冲击只在这段时间出现


def equations(p):
    """逐条列出均衡条件：{(变量, 期): 系数}，期 -1/0/1 为上期/本期/预期下期；第二项为冲击。"""
    h, lam, b = p["habit"], p["htm"], BETA
    s, im = SHARE, dict(IMPORT, ex=p["import_ex"])
    # 家庭和企业面对的实际利率。zc 是信心 (负的风险溢价) 冲击，同时推动消费、投资和购房 (Smets-Wouters 2007)
    real = {("r", 0): 1.0, ("pi", 1): -1.0, ("zc", 0): -1.0}
    scale = lambda d, f: {k: f * v for k, v in d.items()}
    rental = 1 - b * (1 - DELTA)
    return [
        # 储蓄者的欧拉方程（消费习惯）
        ({("cs", 0): 1 + h, ("cs", -1): -h, ("cs", 1): -1, **scale(real, 1 - h)}, {}),
        # 总消费：储蓄者 + 当期收入与房产财富决定的家庭 + 疫情冲击
        ({("c", 0): 1, ("cs", 0): -(1 - lam), ("y", 0): -lam, ("q", 0): -p["wealth"], ("covid", 0): -1}, {}),
        # 企业投资与托宾 q
        ({("i", 0): p["kappa_i"] * (1 + b), ("i", -1): -p["kappa_i"], ("i", 1): -p["kappa_i"] * b,
          ("tq", 0): -1, ("zi", 0): -1}, {}),
        ({("tq", 0): 1, ("tq", 1): -b * (1 - DELTA), ("mc", 1): -rental, ("y", 1): -rental, ("k", 0): rental, **real}, {}),
        ({("k", 0): 1, ("k", -1): -(1 - DELTA), ("i", 0): -DELTA}, {}),
        # 房地产开发投资：房价 + 房企融资条件 zx
        ({("x", 0): p["kappa_x"] * (1 + b) + 1 - XI, ("x", -1): -p["kappa_x"], ("x", 1): -p["kappa_x"] * b,
          ("q", 0): -1, ("zx", 0): -1}, {}),
        # 房价：住房需求 zq，住房存量
        ({("q", 0): 1, ("q", 1): -b * (1 - DELTA_H), ("c", 0): -0.015, ("hs", 0): 0.015, ("zq", 0): -0.015, **real}, {}),
        ({("hs", 0): 1, ("hs", -1): -(1 - DELTA_H), ("x", 0): -DELTA_H}, {}),
        # 政府消费：土地收入下降会压缩支出
        ({("g", 0): 1, ("g", -1): -p["rho_g"], ("q", 0): -(1 - p["rho_g"]) * p["land_g"],
          ("x", 0): -(1 - p["rho_g"]) * p["land_g"]}, {"g": 1}),
        # 出口由外需决定；进口由各项需求的进口含量决定
        ({("ex", 0): 1, ("ex", -1): -1, ("dex", 0): -1}, {}),
        ({("dex", 0): 1, ("dex", -1): -p["rho_ex"]}, {"ex": 1}),
        ({("m", 0): s["m"], ("zm", 0): -s["m"], **{(v, 0): -im[v] * s[v] for v in ("c", "i", "x", "ex")}}, {}),
        ({("zm", 0): 1, ("zm", -1): -p["rho_m"]}, {"m": 1}),
        # 商品市场出清
        ({("y", 0): 1, ("m", 0): s["m"], **{(v, 0): -s[v] for v in ("c", "g", "i", "x", "ex")}}, {}),
        # 生产、工资、边际成本
        ({("y", 0): 1, ("a", 0): -1, ("T", 0): -TECH * p["tech_tfp"], ("k", -1): -ALPHA, ("n", 0): -(1 - ALPHA)}, {}),
        ({("w", 0): 1, ("w", -1): -p["rho_w"], ("c", 0): -(1 - p["rho_w"]), ("n", 0): -(1 - p["rho_w"]) * PHI}, {}),
        ({("mc", 0): 1, ("w", 0): -1, ("y", 0): 1, ("n", 0): -1}, {}),
        # 菲利普斯曲线；出口价格上涨传导到国内
        ({("pi", 0): 1 + b * p["index"], ("pi", 1): -b, ("pi", -1): -p["index"], ("mc", 0): -p["slope"],
          ("zp", 0): -1, ("pxr", 0): -p["pass_px"], ("pxr", -1): p["pass_px"]}, {}),
        ({("zp", 0): 1}, {"p": 1}),
        ({("p", 0): 1, ("p", -1): -1, ("pi", 0): -1}, {}),
        # 央行
        ({("r", 0): 1, ("r", -1): -p["rho_r"], ("pi", 0): -(1 - p["rho_r"]) * p["phi_pi"],
          ("y", 0): -(1 - p["rho_r"]) * p["phi_dy"], ("y", -1): (1 - p["rho_r"]) * p["phi_dy"]}, {"r": 1}),
        # 高技术产出：随出口与总需求变动，加上自身技术进步 T
        ({("yT", 0): 1, ("ex", 0): -p["tech_ex"], ("y", 0): -p["tech_y"], ("T", 0): -1}, {}),
        ({("T", 0): 1, ("T", -1): -1, ("dT", 0): -1}, {}),
        ({("dT", 0): 1, ("dT", -1): -p["rho_T"]}, {"T": 1}),
        # 其余外生过程
        ({("a", 0): 1, ("a", -1): -1, ("da", 0): -1}, {}),
        ({("da", 0): 1}, {"a": 1}),
        ({("zc", 0): 1, ("zc", -1): -p["rho_c"]}, {"zc": 1}),
        ({("zi", 0): 1, ("zi", -1): -p["rho_i"]}, {"zi": 1}),
        # 房企融资收缩有惯性：收紧或放松会持续多个季度
        ({("zx", 0): 1, ("zx", -1): -1, ("dzx", 0): -1}, {}),
        ({("dzx", 0): 1, ("dzx", -1): -p["rho_x"]}, {"zx": 1}),
        ({("zq", 0): 1, ("zq", -1): -0.99}, {"zq": 1}),
        ({("pxr", 0): 1, ("pxr", -1): -0.98}, {"px": 1}),
        ({("covid", 0): 1, ("covid", -1): -0.2}, {"covid": 1}),
        ({("wedge", 0): 1, ("wedge", -1): -0.97}, {"wedge": 1}),
    ]


def solve(p):
    """求 x_t = G x_{t-1} + H e_t（循环约减法）；均衡不存在或不唯一时返回 None。"""
    lead, now, lag, D = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, len(SHOCKS)))
    where = {1: lead, 0: now, -1: lag}
    for row, (terms, shocks) in enumerate(equations(p)):
        for (v, t), coef in terms.items():
            where[t][row, V[v]] += coef
        for e, coef in shocks.items():
            D[row, SHOCKS.index(e)] = coef
    A0, A1, A2, hat = lag, now, lead, now.copy()
    try:
        for _ in range(60):
            left = np.linalg.solve(A1, np.hstack([A0, A2]))
            P, Q = left[:, :N], left[:, N:]
            hat = hat - A2 @ P
            A0, A1, A2 = -A0 @ P, A1 - A0 @ Q - A2 @ P, -A2 @ Q
            if max(np.abs(A0).max(), np.abs(A2).max()) < 1e-11 or np.abs(A2).max() < 1e-13:
                break
        G = -np.linalg.solve(hat, lag)
        M = lead @ G + now
        if not np.isfinite(G).all() or np.abs(lead @ G @ G + now @ G + lag).max() > 1e-7:
            return None
        if np.abs(np.linalg.eigvals(G)).max() > 1 + 1e-6:
            return None
        if np.abs(np.linalg.eigvals(np.linalg.solve(M, lead))).max() > 1 - 1e-6:
            return None
        return G, np.linalg.solve(M, D)
    except np.linalg.LinAlgError:
        return None


def state_space(p):
    """状态 = 当期全部变量 + LAGGED 的 1-4 期滞后。"""
    solution = solve(p)
    if solution is None:
        return None
    G, H = solution
    T, R = np.zeros((NS, NS)), np.zeros((NS, len(SHOCKS)))
    T[:N, :N], R[:N] = G, H
    for j, v in enumerate(LAGGED):
        T[N + j, V[v]] = 1
        for lag in range(1, 4):
            T[N + lag * NL + j, N + (lag - 1) * NL + j] = 1
    return T, R


def yoy(*names):
    row = np.zeros(NS)
    for v in names:
        row[V[v]] += 1
        row[N + 3 * NL + LAGGED.index(v)] -= 1
    return row


def observation(p, quarter):
    """观测方程 y = d + Z s，顺序同 NAMES。"""
    s, infl = SHARE, p["inflation"]
    g = p["growth"] - p["slowdown"] * (int(quarter[:4]) - 2024)      # 潜在增速逐年放缓
    w = property_scale(quarter)
    house = np.zeros(NS)
    house[V["q"]], house[N + LAGGED.index("q")], house[V["pi"]] = 1, -1, 1
    rows = {
        "gdp": (g, yoy("y")),
        "contrib_c": ((s["c"] + s["g"]) * g, s["c"] * yoy("c") + s["g"] * yoy("g")),
        "contrib_nx": ((s["ex"] - s["m"]) * g, s["ex"] * yoy("ex") - s["m"] * yoy("m")),
        "retail": (g + infl + p["c_retail"], yoy("c") + 0.5 * yoy("p") + yoy("wedge")),
        "export": (g + p["c_export"], yoy("ex") + yoy("pxr", "p")),
        "export_price": (0.0, yoy("pxr", "p")),
        "property": (infl + g / w, yoy("p") + yoy("x") / w),
        "tech": (g + p["c_tech"], yoy("yT")),
        "deflator": (infl, yoy("p")),
        "lpr": (p["rate"], 4 * np.eye(NS)[V["r"]]),
        "house": (p["c_house"] / 4, house),
    }
    return np.array([rows[n][0] for n in NAMES]), np.array([rows[n][1] for n in NAMES])


def shock_variance(p, quarter):
    sd = np.array([p[f"s_{e}"] for e in SHOCKS])
    if quarter not in COVID:
        sd[SHOCKS.index("covid")] = 0
    return sd ** 2


def initial_covariance(T, R, p, periods=40):
    """从平衡增长路径出发、经历 periods 个季度冲击后的不确定性。"""
    A, W = T, (R * shock_variance(p, "")) @ R.T
    for _ in range(int(np.log2(periods)) + 1):      # 倍增求和
        W, A = W + A @ W @ A.T, A @ A
    return W


def kalman(p, y, sd, quarters, keep=False):
    """卡尔曼滤波，自动跳过缺失值。返回对数似然；keep=True 时另返回末期状态的均值和协方差。"""
    system = state_space(p)
    if system is None:
        return -np.inf
    T, R = system
    mean, cov, loglik = np.zeros(NS), initial_covariance(T, R, p), 0.0
    for t, quarter in enumerate(quarters):
        mean, cov = T @ mean, T @ cov @ T.T + (R * shock_variance(p, quarter)) @ R.T
        seen = np.isfinite(y[t])
        if not seen.any():
            continue
        d, Z = observation(p, quarter)
        Z = Z[seen]
        gap = y[t, seen] - d[seen] - Z @ mean
        PZ = cov @ Z.T
        try:
            F = cho_factor(Z @ PZ + np.diag(sd[t, seen] ** 2))
        except np.linalg.LinAlgError:
            return -np.inf
        gain = cho_solve(F, PZ.T).T
        mean, cov = mean + gain @ gap, cov - gain @ PZ.T
        cov = (cov + cov.T) / 2
        loglik -= 0.5 * (gap @ cho_solve(F, gap) + seen.sum() * np.log(2 * np.pi)) + np.log(np.diag(F[0])).sum()
    return (loglik, mean, cov, T, R) if keep else loglik


def unpack(theta):
    return dict(zip(KEYS, theta))


def log_posterior(theta, y, sd, quarters):
    if (theta <= LOWER).any() or (theta >= UPPER).any():
        return -np.inf
    return kalman(unpack(theta), y, sd, quarters) - 0.5 * (((theta - MEAN) / SPREAD) ** 2).sum()


def find_mode(y, sd, quarters, start=None, max_iter=60):
    """后验众数。用先验标准差缩放参数，边界用惩罚处理。"""
    lo, hi = (LOWER - MEAN) / SPREAD + 1e-3, (UPPER - MEAN) / SPREAD - 1e-3

    def loss(u):
        value = log_posterior(MEAN + SPREAD * np.clip(u, lo, hi), y, sd, quarters)
        return -value if np.isfinite(value) else 1e5

    def gradient(u):
        h = np.where(u + 2e-3 < hi, 1e-3, -1e-3)
        base = loss(u)
        return np.array([(loss(u + d) - base) / hj for d, hj in zip(np.diag(h), h)])

    u0 = np.zeros(len(KEYS)) if start is None else (start - MEAN) / SPREAD
    result = minimize(loss, u0, jac=gradient, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                      options={"maxiter": max_iter})
    return MEAN + SPREAD * result.x, -result.fun


def curvature_row(j, mode, y, sd, quarters, step=0.02):
    """对数后验在众数处海森矩阵的第 j 行（参数以先验标准差为单位）。"""
    k = len(mode)

    def f(u):
        value = log_posterior(mode + SPREAD * u, y, sd, quarters)
        return value if np.isfinite(value) else np.nan      # 越过参数边界

    ej, row = np.eye(k)[j] * step, np.zeros(k)
    for i in range(j + 1):
        ei = np.eye(k)[i] * step
        row[i] = (f(ei + ej) - f(ei - ej) - f(ej - ei) + f(-ei - ej)) / (4 * step ** 2)
    return row


def proposal_root(rows):
    """由海森矩阵得到随机游走提议分布的协方差平方根；方向上曲率过小或异常时退回先验宽度。"""
    H = np.where(np.isfinite(rows), rows, 0)
    values, vectors = np.linalg.eigh(-(H + np.tril(H, -1).T))
    return SPREAD[:, None] * vectors / np.sqrt(np.maximum(values, 1.0))


def sample_posterior(mode, root, y, sd, quarters, draws, seed, burn=0.25):
    """随机游走 Metropolis；预热期内自动调整步长。返回预热后的抽样和接受率。"""
    rng = np.random.default_rng(seed)
    k = len(mode)
    current, value = mode.copy(), log_posterior(mode, y, sd, quarters)
    chain, scale, accepted, warm = np.empty((draws, k)), 2.0 / np.sqrt(k), 0, int(draws * burn)
    for t in range(draws):
        proposal = current + scale * root @ rng.standard_normal(k)
        new = log_posterior(proposal, y, sd, quarters)
        accept = np.log(rng.random()) < new - value
        if accept:
            current, value = proposal, new
        chain[t] = current
        if t < warm:
            scale *= np.exp((accept - 0.25) / (t + 1) ** 0.6)
        else:
            accepted += accept
    return chain[warm:], accepted / (draws - warm)


def forecast(p, y, sd, quarters, future, conditions):
    """给定条件的预测。

    future: 未来季度列表；conditions: [(权重矩阵 [季度, 指标], 数值, 标准差)]，每条约束未来观测的一个线性组合。
    返回未来观测的条件均值 [季度, 指标] 和协方差（按行展开）。
    """
    _, mean, cov, T, R = kalman(p, y, sd, quarters, keep=True)
    H, m = len(future), len(NAMES)
    # 把未来 H 期的状态写成当前状态与未来冲击的线性函数，得到联合分布
    centre, blocks, load = [], [], np.linalg.cholesky(cov + 1e-10 * np.eye(NS))
    for quarter in future:
        mean = T @ mean
        load = np.hstack([T @ load, R * np.sqrt(shock_variance(p, quarter))])
        d, Z = observation(p, quarter)
        centre.append(d + Z @ mean)
        blocks.append(Z @ load)
    width = blocks[-1].shape[1]
    L = np.vstack([np.hstack([b, np.zeros((m, width - b.shape[1]))]) for b in blocks])
    mu, S = np.concatenate(centre), L @ L.T
    if conditions:
        C = np.array([w.ravel() for w, _, _ in conditions])
        target = np.array([v for _, v, _ in conditions])
        noise = np.diag([e ** 2 for _, _, e in conditions])
        K = np.linalg.solve(C @ S @ C.T + noise, C @ S).T
        mu, S = mu + K @ (target - C @ mu), S - K @ C @ S
    return mu.reshape(H, m), S

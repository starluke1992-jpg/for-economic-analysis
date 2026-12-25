"""中国两部门 DSGE 模型：房价下跌、房企收缩与科技部门扩张。

主体：储蓄者家庭、有房贷的借款者家庭、科技 / 传统两个生产部门、开发商、
      依赖土地收入的地方政府、按平滑泰勒规则行事的央行。
变量都是相对增长趋势的水平值（稳态 Y=1、房价 q=1），一期 = 一个季度。

求解：非线性、逐季意外冲击。每个季度家庭看到新的冲击，预期住房需求会缓慢恢复 (rho_z)、
      科技进步则是永久的，据此求出完整的完全预见路径；只保留当季结果，下个季度再受新冲击。
      冲击大小由目标反推，使房价、房地产投资、科技产出恰好等于给定路径。
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

VARS = ("cs lams hs cb lamb hb b mu C N w Y YT YN pT pN NT NN KT KN IT IN "
        "QT QN mc pi R q H Ih X G").split()
IDX = {v: k for k, v in enumerate(VARS)}
NV = len(VARS)
STEP = 1e-20    # 复步长
TARGETS = ("q", "YT", "X")   # 可指定路径的变量，依次由住房需求 z、科技生产率 a、房企融资 f 驱动
HORIZON = 400   # 每季求解的预见期（季度）。住房存量调整很慢，太短会低估 GDP 损失


class Row:
    """让方程可以写成 x.q、x.Y 的形式。"""

    def __init__(self, a):
        self._a = a

    def __getattr__(self, name):
        return self._a[IDX[name]]


@dataclass
class ChinaParams:
    """带 [拟合] 的参数由 china_calibrate.py 对 2022-2025 年数据拟合得到，其余为常用取值。"""

    # --- 按 2021 年数据校准的份额 (占 GDP) ---
    tech_share: float = 0.09     # 科技部门增加值
    invest_share: float = 0.25   # 企业投资（不含房地产与基建）
    gov_share: float = 0.26      # 政府消费 + 基建
    x_share: float = 0.085       # 房地产开发投资（剔除土地费用）
    sales_share: float = 0.155   # 新房销售额；与 x_share 之差即土地收入
    housing_wealth: float = 3.75 # 住房总值 / 年 GDP
    mortgage: float = 0.326      # 房贷余额 / 年 GDP
    # --- 家庭 ---
    real_rate: float = 0.0101    # 稳态实际利率（季度，已扣除趋势增长）
    wealth_pref: float = 0.0142  # [拟合] 财富偏好：资产缩水时家庭增加储蓄的强度（季度）
    beta_b: float = 0.97         # 借款者贴现因子
    habit: float = 0.5           # 消费习惯
    omega: float = 0.35          # 借款者占劳动收入的份额
    ltv: float = 0.5             # 存量房贷 / 抵押房产价值
    rho_b: float = 0.80          # [拟合，触及下限] 房贷余额调整的惯性
    phi: float = 1.0             # 劳动供给弹性的倒数
    gamma_w: float = 0.9         # 实际工资刚性
    # --- 企业 ---
    delta: float = 0.025         # 资本折旧
    eta: float = 3.0             # 科技品与传统品的替代弹性
    kappa_i: float = 4.0         # 企业投资调整成本
    kappa_h: float = 5.3         # 房地产投资调整成本
    markup_eps: float = 10.0     # 商品替代弹性（稳态加成约 11%）
    calvo: float = 0.858         # [拟合] 价格粘性：每季度不能调价的企业比例
    # --- 政策 ---
    rho_r: float = 0.98          # [拟合] 利率平滑：央行降息缓慢
    phi_pi: float = 2.0          # 对通胀的反应（与 rho_r 难以同时识别，固定）
    phi_dy: float = 1.0          # 对季度产出增速的反应
    rho_z: float = 0.98          # 预期住房需求冲击的持续性
    rho_f: float = 0.98          # 预期房企融资冲击的持续性
    phi_g: float = 0.3           # 土地收入每少 1 元，政府支出减少的数额


def steady_state(p: ChinaParams):
    """闭式稳态，同时反推出与目标份额一致的规模参数。"""
    k = {}
    mc = 1 - 1 / p.markup_eps
    R = 1 + p.real_rate
    rk = R - 1 + p.delta
    k["beta"] = (1 - p.wealth_pref) / R     # 使稳态利率不受财富偏好强度影响
    k["alpha"] = p.invest_share * rk / (p.delta * mc)
    k["slope"] = (1 - p.calvo) * (1 - k["beta"] * p.calvo) / p.calvo
    sT, sN = p.tech_share, 1 - p.tech_share
    KT, KN = (k["alpha"] * mc * s / rk for s in (sT, sN))
    k["AT"], k["AN"] = (s / (K ** k["alpha"] * s ** (1 - k["alpha"]))
                        for s, K in ((sT, KT), (sN, KN)))
    w = (1 - k["alpha"]) * mc
    H = 4 * p.housing_wealth
    k["delta_h"] = p.sales_share / H
    k["xi"] = p.x_share / p.sales_share
    k["Zh"] = p.sales_share / p.x_share ** k["xi"]
    b = 4 * p.mortgage
    hb = b / p.ltv
    hs = H - hb
    C = 1 - p.invest_share - p.gov_share - p.x_share
    cb = p.omega * w - (R - 1) * b - k["delta_h"] * hb
    cs = C - cb
    assert cs > 0 and cb > 0 and hs > 0
    lams, lamb = (1 / ((1 - p.habit) * c) for c in (cs, cb))
    mu = lamb * (1 - p.beta_b * R) / (1 - p.beta_b * p.rho_b)
    k["wealth"] = p.wealth_pref * lams * (hs + b + KT + KN)
    k["js"] = hs * lams * (1 - p.wealth_pref - k["beta"] * (1 - k["delta_h"]))
    k["jb"] = hb * (lamb * (1 - p.beta_b * (1 - k["delta_h"]))
                    - mu * (1 - p.rho_b) * p.ltv)
    k["chi"] = w / C
    k["land"] = p.sales_share - p.x_share
    k["Rss"], k["mcss"] = R, mc
    values = dict(cs=cs, lams=lams, hs=hs, cb=cb, lamb=lamb, hb=hb, b=b, mu=mu,
                  C=C, N=1.0, w=w, Y=1.0, YT=sT, YN=sN, pT=mc, pN=mc, NT=sT, NN=sN,
                  KT=KT, KN=KN, IT=p.delta * KT, IN=p.delta * KN, QT=1.0, QN=1.0,
                  mc=mc, pi=1.0, R=R, q=1.0, H=H, Ih=p.sales_share, X=p.x_share,
                  G=p.gov_share)
    return np.array([values[v] for v in VARS]), k


def residuals(m, x, f, z, a, fin, p: ChinaParams, k):
    """32 个均衡条件。m / x / f 为上期 / 本期 / 下期。

    z 为住房需求，a 为科技生产率，fin 为开发商扣除融资成本后能拿到的销售收入比例。
    """
    al, dh = k["alpha"], k["delta_h"]
    sdf = k["beta"] * f.lams / x.lams
    # 财富偏好：资产缩水时 save 变小，家庭更想储蓄、更少消费
    wealth = x.q * x.hs + x.b + x.QT * x.KT + x.QN * x.KN
    save = 1 - k["wealth"] / (wealth * x.lams)
    adj = lambda g, kap: 0.5 * kap * (g - 1) ** 2
    dadj = lambda g, kap: kap * (g - 1)

    def capital(i):
        K, Km, I, Im, If = (getattr(o, n + i) for o, n in
                            ((x, "K"), (m, "K"), (x, "I"), (m, "I"), (f, "I")))
        Q, Qf = getattr(x, "Q" + i), getattr(f, "Q" + i)
        gr, grf = I / Im, If / I
        return [
            K - (1 - p.delta) * Km - I * (1 - adj(gr, p.kappa_i)),
            Q * (1 - adj(gr, p.kappa_i) - dadj(gr, p.kappa_i) * gr)
            + sdf * Qf * dadj(grf, p.kappa_i) * grf ** 2 - 1,
            Q * save - sdf * (al * getattr(f, "p" + i) * getattr(f, "Y" + i) / K
                       + (1 - p.delta) * Qf),
        ]

    gx, gxf = x.X / m.X, f.X / x.X
    land = fin * x.q * x.Ih - x.X
    return [
        # 储蓄者：消费、债券、住房
        x.lams * (x.cs - p.habit * m.cs) - 1,
        save - sdf * x.R / f.pi,
        x.q * save - z * k["js"] / (x.hs * x.lams) - sdf * (1 - dh) * f.q,
        # 借款者：消费、预算、房贷约束、房贷、住房
        x.lamb * (x.cb - p.habit * m.cb) - 1,
        x.cb + x.q * (x.hb - (1 - dh) * m.hb) + m.R * m.b / x.pi - x.b
        - p.omega * x.w * x.N,
        x.b - p.rho_b * m.b / x.pi - (1 - p.rho_b) * p.ltv * x.q * x.hb,
        x.lamb - x.mu - p.beta_b * (x.R * f.lamb - p.rho_b * f.mu) / f.pi,
        x.q * x.lamb - z * k["jb"] / x.hb - p.beta_b * (1 - dh) * f.q * f.lamb
        - x.mu * (1 - p.rho_b) * p.ltv * x.q,
        # 劳动与工资
        x.C - x.cs - x.cb,
        np.log(x.w) - p.gamma_w * np.log(m.w)
        - (1 - p.gamma_w) * np.log(k["chi"] * x.C * x.N ** p.phi),
        x.N - x.NT - x.NN,
        # 两部门生产与需求
        x.YT - a * k["AT"] * m.KT ** al * x.NT ** (1 - al),
        x.YN - k["AN"] * m.KN ** al * x.NN ** (1 - al),
        x.pT * (1 - al) * x.YT / x.NT - x.w,
        x.pN * (1 - al) * x.YN / x.NN - x.w,
        x.pT - x.mc * (p.tech_share * x.Y / x.YT) ** (1 / p.eta),
        x.pN - x.mc * ((1 - p.tech_share) * x.Y / x.YN) ** (1 / p.eta),
        x.Y ** (1 - 1 / p.eta)
        - p.tech_share ** (1 / p.eta) * x.YT ** (1 - 1 / p.eta)
        - (1 - p.tech_share) ** (1 / p.eta) * x.YN ** (1 - 1 / p.eta),
        *capital("T"), *capital("N"),
        # 菲利普斯曲线（Rotemberg，斜率与 Calvo 等价）与利率规则
        (x.pi - 1) * x.pi - sdf * f.Y / x.Y * (f.pi - 1) * f.pi
        - k["slope"] * (x.mc / k["mcss"] - 1),
        np.log(x.R / k["Rss"]) - p.rho_r * np.log(m.R / k["Rss"])
        - (1 - p.rho_r) * (p.phi_pi * np.log(x.pi) + p.phi_dy * np.log(x.Y / m.Y)),
        # 住房市场与开发商
        x.H - x.hs - x.hb,
        x.H - (1 - dh) * m.H - x.Ih,
        x.Ih - k["Zh"] * x.X ** k["xi"],
        fin * k["xi"] * x.q * x.Ih / x.X - 1 - adj(gx, p.kappa_h) - dadj(gx, p.kappa_h) * gx
        + sdf * dadj(gxf, p.kappa_h) * gxf ** 2,
        # 地方政府与商品市场出清（调整成本视为返还，不占用产出）
        x.G - p.gov_share + p.phi_g * (k["land"] - land),
        x.Y - x.C - x.IT - x.IN - x.G - x.X,
    ]


def solve_path(x_init, guess, shocks, targets, p, k, cache, tol=1e-9, max_iter=80):
    """给定上期状态，解出此后 T 期的完全预见路径；终端条件为不再变化。

    targets: {变量名: 当期目标值}，通过调整对应的冲击恰好达标。
    雅可比分解存放在 cache 里跨季度复用，收敛变慢时才重新计算。
    """
    T = guess.shape[1]
    X, shocks = guess.copy(), np.array(shocks, dtype=float)
    active = [(j, IDX[v], targets[v]) for j, v in enumerate(TARGETS) if v in targets]
    decay = np.array([p.rho_z, 1.0, p.rho_f])[:, None] ** np.arange(T)
    n = NV * T
    size = n + len(active)

    def stack(path):
        lag = np.concatenate([x_init[:, None], path[:, :-1]], axis=1)
        lead = np.concatenate([path[:, 1:], path[:, -1:]], axis=1)
        return [lag, path, lead]

    def evaluate(blocks, s):
        expected = np.exp(np.log(s)[:, None] * decay)      # 家庭预期的冲击路径
        r = residuals(*(Row(b) for b in blocks), *expected, p, k)
        return np.array([np.broadcast_to(v, T) for v in r])

    def full_residual(path, s):
        r = evaluate(stack(path), s).T.ravel()
        return np.concatenate([r, [path[i, 0] - tgt for _, i, tgt in active]])

    def factorize(path, sh):
        rows, cols, vals = [], [], []
        blocks = [b.astype(complex) for b in stack(path)]
        t = np.arange(T)
        for which in range(3):                       # 滞后 / 当期 / 超前
            col_t = np.minimum(t + which - 1, T - 1)
            keep = col_t >= 0
            for v in range(NV):
                blocks[which][v] += 1j * STEP        # 复步长求导，精确到机器精度
                d = evaluate(blocks, sh).imag / STEP
                blocks[which][v] -= 1j * STEP
                for e in np.flatnonzero(np.any(d != 0, axis=1)):
                    rows.append(t[keep] * NV + e)
                    cols.append(col_t[keep] * NV + v)
                    vals.append(d[e, keep])
        for c, (j, i, _) in enumerate(active):
            s = sh.astype(complex)
            s[j] += 1j * STEP
            d = (evaluate(stack(path), s).imag / STEP).T.ravel()
            nz = np.flatnonzero(d)
            rows += [nz, [n + c]]
            cols += [np.full(nz.size, n + c), [i]]
            vals += [d[nz], [1.0]]
        index = (np.concatenate(rows), np.concatenate(cols))
        return splu(coo_matrix((np.concatenate(vals), index), shape=(size, size)).tocsc())

    def move(step, lam):
        path, sh = X + lam * step[:n].reshape(T, NV).T, shocks.copy()
        for c, (j, _, _) in enumerate(active):
            sh[j] += lam * step[n + c]
        with np.errstate(all="ignore"):
            res = full_residual(path, sh)
        size_ = np.abs(res).max()
        return path, sh, res, size_ if np.isfinite(size_) else np.inf

    F = full_residual(X, shocks)
    err = np.abs(F).max()
    for _ in range(max_iter):
        if err < tol:
            return X, shocks
        fresh = cache.get("lu") is None
        if fresh:
            cache["lu"] = factorize(X, shocks)
        step = cache["lu"].solve(-F)
        lam, trial = 1.0, move(step, 1.0)
        if trial[3] > 0.6 * err:
            cache["lu"] = None                       # 旧分解已不够准，下一步重算
            if not fresh:
                continue
            while trial[3] > (1 - 0.1 * lam) * err:
                lam /= 2
                if lam < 1e-4:
                    raise RuntimeError("牛顿法线搜索失败")
                trial = move(step, lam)
        X, shocks, F, err = trial
    raise RuntimeError("牛顿法未收敛")


def simulate(p: ChinaParams, periods, paths, horizon=HORIZON):
    """逐季引入意外冲击。

    paths: {变量名: 相对稳态的目标路径}，变量须在 TARGETS 中。没有给出的变量不受冲击；
    路径取 NaN 的季度不设目标，冲击按预期自行衰减。
    返回 {变量名: 长度 periods+1 的数组}，第 0 期为稳态，另含反推的冲击 z、a、f。
    """
    xss, k = steady_state(p)
    guess = np.tile(xss[:, None], (1, horizon))
    out = np.empty((NV, periods + 1))
    out[:, 0] = xss
    history = np.ones((3, periods + 1))
    persistence = np.array([p.rho_z, 1.0, p.rho_f])
    x_prev, shocks, cache, previous = xss, np.ones(3), {}, None
    for t in range(1, periods + 1):
        targets = {v: path[t - 1] * xss[IDX[v]] for v, path in paths.items()
                   if np.isfinite(path[t - 1])}
        if set(targets) != previous:
            cache, previous = {}, set(targets)
        guess, shocks = solve_path(x_prev, guess, shocks ** persistence, targets, p, k, cache)
        x_prev = guess[:, 0].copy()
        out[:, t], history[:, t] = x_prev, shocks
        guess = np.concatenate([guess[:, 1:], guess[:, -1:]], axis=1)
    res = {v: out[i] for v, i in IDX.items()}
    res["z"], res["a"], res["f"] = history
    return res

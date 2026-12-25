"""估计 china_estimated.py 的参数，后验抽样保存到 china_posterior.npz。

运行：python dsge/china_estimate.py（4 核约 3 分钟）
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import china_estimated as model
from china_quarterly_data import QUARTERS, SD, Y

OUTPUT = Path(__file__).with_name("china_posterior.npz")
CHAINS, DRAWS, KEEP = 4, 16000, 100      # 每条链保留 KEEP 个等距抽样用于预测


def mode_from(seed):
    start = None
    if seed:
        start = np.clip(model.MEAN + 0.7 * model.SPREAD * np.random.default_rng(seed).standard_normal(len(model.MEAN)),
                        model.LOWER + 0.05 * model.SPREAD, model.UPPER - 0.05 * model.SPREAD)
    return model.find_mode(Y, SD, QUARTERS, start)


def chain_from(mode, root, seed):
    return model.sample_posterior(mode, root, Y, SD, QUARTERS, DRAWS, seed)


def split_rhat(chains):
    """收敛诊断：每条链拆成两半，比较链间与链内方差；接近 1 表示收敛。"""
    half = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    within = parts.var(axis=1, ddof=1).mean(axis=0)
    return np.sqrt(1 - 1 / half + parts.mean(axis=1).var(axis=0, ddof=1) / within)


def main():
    with Pool(CHAINS) as pool:
        modes = pool.map(mode_from, range(CHAINS), chunksize=1)
        print("各起点的对数后验：", [f"{v:.2f}" for _, v in modes])
        mode = max(modes, key=lambda m: m[1])[0]
        rows = pool.map(partial(model.curvature_row, mode=mode, y=Y, sd=SD, quarters=QUARTERS), range(len(mode)))
        root = model.proposal_root(np.array(rows))
        results = pool.map(partial(chain_from, mode, root), range(CHAINS), chunksize=1)
    chains = np.array([c for c, _ in results])
    rhat = split_rhat(chains)
    print("接受率：", [f"{a:.2f}" for _, a in results], f" R-hat 最大 {rhat.max():.3f} ({model.KEYS[rhat.argmax()]})，中位 {np.median(rhat):.3f}")
    flat = chains.reshape(-1, len(mode))
    print(f"{'参数':12}{'先验均值':>8}{'众数':>8}{'后验均值':>8}{'10%':>8}{'90%':>8}")
    for j, name in enumerate(model.KEYS):
        lo, hi = np.percentile(flat[:, j], [10, 90])
        print(f"{name:12}{model.MEAN[j]:10.3f}{mode[j]:10.3f}{flat[:, j].mean():10.3f}{lo:10.3f}{hi:10.3f}")
    pick = np.linspace(0, chains.shape[1] - 1, KEEP).astype(int)
    np.savez_compressed(OUTPUT, keys=model.KEYS, mode=mode, draws=chains[:, pick].reshape(-1, len(mode)))
    print(f"已保存 {OUTPUT}")


if __name__ == "__main__":
    main()

"""Statistics for paired card-game matches. The unit of analysis is always the DEAL. Needs only numpy."""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

_N = NormalDist()


def t_quantile(p: float, df: int) -> float:
    """Student t quantile (Cornish-Fisher expansion; relative error below 0.1% for df >= 20)."""
    z = _N.inv_cdf(p)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def mean_ci(x: np.ndarray, alpha: float) -> Tuple[float, float, float, float]:
    n = len(x)
    m, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))
    h = t_quantile(1 - alpha / 2, n - 1) * se
    return m, se, m - h, m + h


def bootstrap_ci(x: np.ndarray, alpha: float, reps: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[rng.integers(len(x), size=(500, len(x)))].mean(1) for _ in range(reps // 500)])
    return tuple(float(v) for v in np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def sign_flip_p(x: np.ndarray, reps: int = 20000, seed: int = 0) -> float:
    """One-sided p-value for mean > 0. Under H0 (equal agents) swapping A and B flips each deal's sign."""
    rng = np.random.default_rng(seed)
    obs, hits = x.mean() - 1e-12, 0
    for _ in range(reps // 500):
        hits += int(((rng.integers(0, 2, size=(500, len(x))) * 2 - 1) @ x / len(x) >= obs).sum())
    return (hits + 1) / (reps // 500 * 500 + 1)


def deals_needed(sd: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Deals for a one-sided level-alpha test to detect a true margin `delta` with the given power."""
    return math.ceil(((_N.inv_cdf(1 - alpha) + _N.inv_cdf(power)) * sd / delta) ** 2)


def elo(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 400 * math.log10(p / (1 - p))


def summarize(margins: Sequence[float], alpha: float, tie_break: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """`margins`: A minus B, one number per deal (already averaged over that deal's seatings).

    `tie_break` decides only who won a deal whose margin is exactly 0 (sj: card points when the levels are equal).
    """
    x = np.asarray(margins, float)
    if len(x) < 20:
        raise ValueError("at least 20 deals are needed")
    m, se, lo, hi = mean_ci(x, alpha)
    blo, bhi = bootstrap_ci(x, alpha)
    order = np.sign(x)
    if tie_break is not None:
        order = np.where(order == 0, np.sign(np.asarray(tie_break, float)), order)
    wins = (order + 1) / 2
    p, pse, plo, phi = mean_ci(wins, alpha)
    return {
        "deals": len(x), "margin": m, "se": se, "ci": [lo, hi], "bootstrap_ci": [blo, bhi], "sd_per_deal": float(x.std(ddof=1)),
        "p_one_sided": sign_flip_p(x), "deal_win_rate": p, "deal_win_rate_ci": [max(0.0, plo), min(1.0, phi)],
        "deal_elo": elo(p), "deal_elo_ci": [elo(plo), elo(phi)],
    }

"""Score and threshold arithmetic of detection, free of torch.

`standard_z` is the standard KGW score of a text, kept next to Z_cal for comparison; `threshold_at_fpr` is the empirical
`1 - fpr` quantile of the Z scores of innocent text (upper interpolation), `worst_case_threshold` the largest of several
sources' thresholds and the source it belongs to, so that no source alone is flagged more often than `fpr`, `tpr_at` the
share of scores strictly above a threshold, and `bootstrap_tpr_ci` its 95% interval under the worst-case threshold, by
a bootstrap; `flagged_by_source` gives the share and its interval under each source's own threshold, reported
next to the worst case; `clopper_pearson` is the exact interval of a false-positive rate under a fixed threshold."""
from __future__ import annotations

import math

import numpy as np


def standard_z(hits: float, triggers: int, gamma: float) -> float:
    """The standard KGW score `(H − γN) / sqrt(Nγ(1−γ))` over N triggered positions with H green hits, 0.0 without
    triggers."""
    if triggers == 0:
        return 0.0
    return (hits - gamma * triggers) / (math.sqrt(gamma * (1.0 - gamma)) * math.sqrt(triggers))


def threshold_at_fpr(null_z, fpr: float = 0.01) -> float:
    """Empirical `1 − fpr` quantile of the null Z scores with upper interpolation."""
    return float(np.quantile(np.asarray(null_z, dtype=np.float64), 1.0 - fpr, method="higher"))


def tpr_at(z, threshold: float) -> float:
    """Share of Z scores strictly above `threshold`."""
    return float(np.mean(np.asarray(z, dtype=np.float64) > threshold))


def worst_case_threshold(null_sources: dict, fpr: float = 0.01) -> tuple[object, float]:
    """The largest of the per-source `1 - fpr` quantiles of `null_sources` (source -> scores), so that no source exceeds
    `fpr` on its own, and the source it belongs to."""
    per_source = {source: threshold_at_fpr(z, fpr) for source, z in null_sources.items()}
    worst = max(per_source, key=per_source.get)
    return worst, per_source[worst]


def bootstrap_tpr_ci(wm_z, null_sources, fpr: float = 0.01, n_boot: int = 1000, random_state: int = 0) -> tuple[float, float]:
    """The 2.5 and 97.5 percentiles of the share of `wm_z` above the worst-case threshold over `n_boot` resamples
    (default 1,000): the watermarked scores and every null source are resampled on their own (with replacement) and the
    threshold is recomputed from the resamples, so the interval holds the uncertainty of the threshold as well as of the
    share."""
    wm = np.asarray(wm_z, dtype=np.float64)
    nulls = [np.asarray(z, dtype=np.float64) for z in null_sources]
    rng = np.random.default_rng(random_state)
    tprs = np.empty(n_boot)
    for i in range(n_boot):
        wm_sample = rng.choice(wm, size=wm.size, replace=True)
        samples = [rng.choice(null, size=null.size, replace=True) for null in nulls]
        tprs[i] = tpr_at(wm_sample, worst_case_threshold(dict(enumerate(samples)), fpr)[1])
    return float(np.percentile(tprs, 2.5)), float(np.percentile(tprs, 97.5))


def flagged_by_source(z, null_sources: dict, fpr: float = 0.01) -> dict:
    """Per innocent source (source -> scores): its own threshold, the share of `z` above it and the share's 95% interval by
    the bootstrap with that source alone. The worst case is the largest of these thresholds; next to it, these
    shares show which source costs the watermark how much of its detection rate."""
    rates = {}
    for source, null_z in null_sources.items():
        threshold = threshold_at_fpr(null_z, fpr)
        rates[source] = {"threshold": threshold, "tpr": tpr_at(z, threshold), "tpr_ci": list(bootstrap_tpr_ci(z, [null_z], fpr))}
    return rates


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q for i in range(k + 1)]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(term - top) for term in terms))


def _bisect(f, target: float, increasing: bool, steps: int = 100) -> float:
    """The p in [0, 1] where the monotone f(p) crosses `target`."""
    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """The exact (Clopper-Pearson) 1 - alpha interval of a binomial share: k successes in n trials, for example the texts
    of an innocent source flagged under a fixed threshold. Lower bound: the p with P(X >= k) = alpha / 2 (0 for k = 0);
    upper bound: the p with P(X <= k) = alpha / 2 (1 for k = n)."""
    lower = 0.0 if k == 0 else _bisect(lambda p: 1.0 - _binomial_cdf(k - 1, n, p), alpha / 2, increasing=True)
    upper = 1.0 if k == n else _bisect(lambda p: _binomial_cdf(k, n, p), alpha / 2, increasing=False)
    return lower, upper

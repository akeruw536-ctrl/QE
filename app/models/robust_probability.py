"""
Robust probability model for "Ends Between" (EXPIRYRANGE) contracts.

WHY THIS EXISTS -- what the journal and the candle history showed
------------------------------------------------------------------
* 1HZ10V / R_10 are constant-volatility Gaussian random walks: 1-minute
  sigma is the same every day (CV 2-3 %), excess kurtosis ~0, lag-1
  autocorrelation ~0, variance ratio VR(2) ~1. The rolling 20-candle
  volatility has EXACTLY the spread pure sampling noise would give, so the
  "volatility regime" it reports is estimation noise, not information.
* The old pipeline rescaled its bootstrap pool to that noisy 20-candle
  number and then traded when it read LOW. Selecting on a low noisy
  estimate guarantees the true sigma is higher than estimated, so the
  model was over-confident exactly when it felt surest (wide barriers:
  model 79 %, Deriv 61 %, actual 54 %).
* Picking the highest-edge width out of 9 then adds a winner's curse on
  top. In 1,503 journal trades the claimed edge had zero relationship with
  the realised edge (correlation -0.02).
* RDBEAR / RDBULL are the same Gaussian walk plus ONE scheduled jump
  every day at 00:00 UTC (3-18 %, i.e. 15-90 one-minute sigmas). A 2-minute
  contract that spans it cannot stay inside a ~0.2 % barrier.

WHAT THIS MODULE DOES
---------------------
1. `estimate_sigma`: one long-window, outlier-trimmed volatility estimate
   (the trim removes scheduled jumps), together with how uncertain it is
   (sampling error from n, kurtosis, plus a model-risk floor).
2. `prob_inside`: the PREDICTIVE probability of finishing inside the
   barriers, integrating over the volatility uncertainty (Gauss-Hermite
   quadrature over log sigma). Returns the probability and its standard
   deviation, so the engine can demand an edge on a conservative LOWER
   bound instead of on a point estimate.
3. `spans_scheduled_jump`: hard block for contracts that cross a known
   jump time.

Pure numpy/math; no network, no scipy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_SQRT2 = math.sqrt(2.0)
_MAD_TO_SIGMA = 0.6745          # median(|x|) / 0.6745 = sigma for a zero-mean Gaussian


def norm_cdf(x) -> np.ndarray:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return np.array([0.5 * (1.0 + math.erf(v / _SQRT2)) for v in x])


# ------------------------------------------------------------------ sigma
@dataclass
class SigmaEstimate:
    sigma: float            # per-candle sigma of log returns (zero-mean)
    rel_sd: float           # standard deviation of log(sigma): estimation + model risk
    n_used: int             # returns kept after trimming
    n_trimmed: int          # returns removed as outliers / scheduled jumps
    excess_kurtosis: float  # of the kept returns
    pool: np.ndarray        # the kept returns (a clean bootstrap pool)


def estimate_sigma(returns, trim: float = 5.0, model_risk: float = 0.02,
                   min_n: int = 60) -> Optional[SigmaEstimate]:
    """Long-window robust volatility.

    * zero-mean: a random walk has no usable drift (journal t-stats < 1.1),
      and estimating one only adds noise;
    * outliers beyond `trim` robust sigmas are dropped. For Gaussian data
      that removes ~6e-7 of the sample; a 15-90 sigma jump is removed
      whole, so it cannot inflate sigma or poison a bootstrap pool;
    * rel_sd combines sampling error sqrt((kurt+2)/(4n)) with a
      `model_risk` floor for "the process is not quite what we think".
    Returns None when there is not enough clean data.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < min_n:
        return None
    robust = float(np.median(np.abs(r))) / _MAD_TO_SIGMA
    if robust <= 0.0:
        return None
    keep = np.abs(r) <= trim * robust
    used = r[keep]
    n = len(used)
    if n < min_n:
        return None
    m2 = float(np.mean(used ** 2))
    if m2 <= 0.0:
        return None
    kurt = float(np.clip(np.mean(used ** 4) / (m2 ** 2) - 3.0, 0.0, 20.0))
    rel_sd = math.sqrt((kurt + 2.0) / (4.0 * n) + model_risk ** 2)
    return SigmaEstimate(sigma=math.sqrt(m2), rel_sd=rel_sd, n_used=n, n_trimmed=int(len(r) - n),
                         excess_kurtosis=kurt, pool=used)


# ------------------------------------------------------------ probability
@dataclass
class ProbEstimate:
    p: float        # predictive probability of finishing inside the barriers
    sd: float       # standard deviation of that probability due to sigma uncertainty
    p_plain: float  # same barriers with sigma fixed at its point estimate (diagnostic)

    def lower(self, z: float) -> float:
        return max(0.0, self.p - z * self.sd)


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(21)
_GH_W = _GH_W / _GH_W.sum()


def prob_inside(sig: SigmaEstimate, lower_offset: float, upper_offset: float, price: float,
                steps: float, drift_total: float = 0.0) -> ProbEstimate:
    """P(price at expiry in [price+lower_offset, price+upper_offset]).

    The terminal log move is Normal(drift_total, sigma^2 * steps) with sigma
    itself log-normally uncertain (mean log sigma_hat, sd sig.rel_sd). The
    quadrature over that uncertainty is what turns a point estimate into an
    honest predictive probability + standard deviation.
    `lower_offset` is negative, `upper_offset` positive (price points).
    """
    if price <= 0 or steps <= 0 or upper_offset <= 0 or lower_offset >= 0:
        return ProbEstimate(0.0, 0.0, 0.0)
    a = math.log1p(lower_offset / price)
    b = math.log1p(upper_offset / price)
    root_t = math.sqrt(steps)

    def inside(sigma: np.ndarray) -> np.ndarray:
        scale = sigma * root_t
        return norm_cdf((b - drift_total) / scale) - norm_cdf((a - drift_total) / scale)

    sig_k = sig.sigma * np.exp(sig.rel_sd * _GH_X)
    p_k = inside(sig_k)
    p = float(np.sum(_GH_W * p_k))
    sd = float(math.sqrt(max(np.sum(_GH_W * (p_k - p) ** 2), 0.0)))
    p_plain = float(inside(np.array([sig.sigma]))[0])
    return ProbEstimate(p=min(max(p, 0.0), 1.0), sd=sd, p_plain=p_plain)


# -------------------------------------------------------- scheduled jumps
def parse_jump_times(raw: str) -> Dict[str, List[int]]:
    """'RDBEAR:00:00,RDBULL:00:00' -> {'RDBEAR': [0], 'RDBULL': [0]} (seconds
    after 00:00 UTC). A symbol may appear several times."""
    out: Dict[str, List[int]] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) != 3:
            raise ValueError(f"'{part}' must look like SYMBOL:HH:MM")
        sym, hh, mm = bits[0].strip(), int(bits[1]), int(bits[2])
        if not sym or not (0 <= hh <= 23) or not (0 <= mm <= 59):
            raise ValueError(f"'{part}' has an invalid symbol or time")
        out.setdefault(sym, []).append(hh * 3600 + mm * 60)
    return out


def spans_scheduled_jump(symbol: str, jumps: Dict[str, List[int]], start_epoch: float,
                         duration_minutes: float, guard_seconds: float = 60.0) -> Optional[str]:
    """Return 'HH:MM UTC' if a known jump falls inside the contract's life
    (padded by `guard_seconds` each side for clock skew and entry latency)."""
    lo = start_epoch - guard_seconds
    hi = start_epoch + duration_minutes * 60.0 + guard_seconds
    day0 = math.floor(start_epoch / 86400.0) * 86400
    for sod in jumps.get(symbol, []):
        for k in (-1, 0, 1):
            t = day0 + k * 86400 + sod
            if lo <= t <= hi:
                return f"{sod // 3600:02d}:{(sod % 3600) // 60:02d} UTC"
    return None


# ------------------------------------------------------- volatility break
def chi2_sf(x: float, k: int) -> float:
    """P(chi-square_k > x) by the Wilson-Hilferty cube-root normal approximation
    (accurate to ~1e-3 relative for k >= 10 in the tails that matter here)."""
    if x <= 0:
        return 1.0
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
    return 0.5 * math.erfc(z / _SQRT2)


def scheduled_jump_mask(symbol: str, jumps: Dict[str, List[int]], now: float, m: int,
                        gran: int = 60) -> np.ndarray:
    """True for those of the last `m` candle returns (oldest first) whose minute contains a
    scheduled jump (padded by one candle each side), so the break guard can ignore them."""
    mask = np.zeros(m, dtype=bool)
    if symbol not in jumps:
        return mask
    day0 = math.floor(now / 86400.0) * 86400
    cur = math.floor(now / gran) * gran
    for j in range(1, m + 1):                      # j = 1 is the newest return
        e = cur - (j - 1) * gran
        for sod in jumps[symbol]:
            for k in (-1, 0, 1):
                t = day0 + k * 86400 + sod
                if e - gran <= t < e + 2 * gran:
                    mask[m - j] = True
    return mask


def vol_break(returns, sigma: float, m: int = 30, p_crit: float = 1e-4, max_sigmas: float = 7.0,
              ignore: Optional[np.ndarray] = None) -> Optional[str]:
    """Has the process changed? Looks at the last `m` returns against the long-run sigma:
    a single move beyond `max_sigmas`, or a sum of squares whose chi-square tail
    probability is below `p_crit`, returns a short reason; otherwise None. Under the
    constant-sigma Gaussian walk both fire about once in 10,000 candles, so it costs almost
    nothing in calm markets and stops trading when something structural happens."""
    r = np.asarray(returns, dtype=float)[-m:]
    if len(r) < m or sigma <= 0:
        return None
    if ignore is not None and len(ignore) == m:
        r = r[~ignore]
    if len(r) < max(8, m // 2):
        return None
    big = float(np.max(np.abs(r))) / sigma
    if big > max_sigmas:
        return f"move of {big:.1f} sigma"
    stat = float(np.sum(r ** 2)) / (sigma ** 2)
    if chi2_sf(stat, len(r)) < p_crit:
        return f"variance x{stat / len(r):.1f} of normal"
    return None

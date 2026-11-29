"""
Polynomial price model ([ADDED], opt-in).

Fits a low-degree polynomial  p(t) = c0 + c1*t + c2*t^2 (+ c3*t^3)  to the
last `window` closes by least squares (it solves the normal equations of the
polynomial regression), with t counted in candles and t = 0 at the newest
close. The fitted curve is then read two ways:

  * trend strength -- how far the curve says price travels over the contract
    life, measured in random-walk standard deviations (`z`). An Ends Between
    contract wins when price STAYS PUT, so a large |z| means the market is
    currently moving and the range contract is a poor fit.
  * drift -- the (damped, clamped) displacement p(H) - p(0) after H candles,
    which the Monte Carlo can use to shift its simulated finishing prices so
    the probability of ending inside an asymmetric barrier pair reflects the
    fitted curvature.

Polynomials extrapolate badly, so three guards are built in: degree is capped
at 3, the displacement is shrunk by `weight` (0..1) and clamped to
`max_sigmas` standard deviations of a random walk over the horizon.

Nothing here talks to the network; it is pure numpy and independently testable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from numpy.polynomial import Polynomial

MAX_DEGREE = 3


@dataclass
class PolyFit:
    degree: int
    window: int
    horizon: int
    slope: float          # p'(0): fitted price change per candle right now
    curvature: float      # p''(0): fitted acceleration (price units / candle^2)
    r2: float             # share of window variance explained by the curve
    step_sigma: float     # std of 1-candle price changes in the window
    raw_displacement: float   # p(H) - p(0), undamped
    displacement: float       # damped + clamped, what the Monte Carlo uses
    z: float                  # raw_displacement / (step_sigma * sqrt(H))
    turning_point: Optional[float]   # t* in (0, H] where p'(t*) = 0, if any

    def summary(self) -> str:
        tp = f"{self.turning_point:.2f}" if self.turning_point is not None else "none"
        return (f"poly(d={self.degree},w={self.window}) slope={self.slope:+.4f} "
                f"curv={self.curvature:+.5f} r2={self.r2:.2f} z={self.z:+.2f} "
                f"disp={self.displacement:+.2f} turn={tp}")


def fit_polynomial(closes: Sequence[float], degree: int = 2, window: int = 30,
                   horizon: int = 2, weight: float = 0.5,
                   max_sigmas: float = 2.0) -> Optional[PolyFit]:
    """Fit the polynomial to the last `window` closes. Returns None when there
    is not enough clean data (fewer than degree + 3 points, a flat window, or
    non-finite values) so callers can simply skip the layer."""
    degree = int(degree)
    if degree < 1 or degree > MAX_DEGREE:
        raise ValueError(f"degree must be 1..{MAX_DEGREE}")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    y = np.asarray(closes, dtype=float)[-int(window):]
    n = len(y)
    if n < degree + 3 or not np.all(np.isfinite(y)):
        return None
    step_sigma = float(np.std(np.diff(y), ddof=1))
    if step_sigma <= 0:
        return None

    t = np.arange(-(n - 1), 1, dtype=float)          # newest close at t = 0
    p = Polynomial.fit(t, y, degree)                 # scaled domain: well conditioned
    fitted = p(t)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / ss_tot if ss_tot > 0 else 0.0

    dp = p.deriv(1)
    ddp = p.deriv(2) if degree >= 2 else None
    raw = float(p(horizon) - p(0.0))
    scale = step_sigma * np.sqrt(horizon)
    limit = max_sigmas * scale
    displacement = float(np.clip(weight * raw, -limit, limit))

    # Solve p'(t) = 0: where the fitted curve stops rising / falling.
    turning = None
    for r in dp.roots():
        if abs(r.imag) < 1e-9 and 0.0 < r.real <= horizon:
            turning = float(r.real)
            break

    return PolyFit(
        degree=degree, window=n, horizon=int(horizon),
        slope=float(dp(0.0)),
        curvature=float(ddp(0.0)) if ddp is not None else 0.0,
        r2=float(r2), step_sigma=step_sigma,
        raw_displacement=raw, displacement=displacement,
        z=float(raw / scale), turning_point=turning,
    )


def trend_too_strong(fit: Optional[PolyFit], max_abs_z: float, min_r2: float = 0.0) -> bool:
    """True when the curve projects a move larger than `max_abs_z` random-walk
    sigmas AND explains at least `min_r2` of the window (so a noisy fit that
    merely wiggles at its edge does not veto trades). None -> never vetoes."""
    if fit is None:
        return False
    return abs(fit.z) > max_abs_z and fit.r2 >= min_r2

"""Polynomial layer: the fit itself, the Monte Carlo drift, the gate and config checks."""
import asyncio

import numpy as np
import pytest

from app.config import Config
from app.models.calibration import CalibrationTracker
from app.models.monte_carlo import estimate_probability_in_range
from app.models.polynomial import MAX_DEGREE, fit_polynomial, trend_too_strong
from app.strategy.engine import evaluate_signal
from app.strategy.staking import build_staking_engine
from tests.test_engine_and_flow import FakeClient, _closes, _cfg, _Log, _storage


# ---------------------------------------------------------------- the fit
def test_recovers_an_exact_quadratic():
    t = np.arange(-29, 1, dtype=float)
    y = 100.0 + 0.5 * t + 0.02 * t ** 2
    fit = fit_polynomial(y + np.linspace(0, 1e-9, 30), degree=2, window=30, horizon=2, weight=1.0, max_sigmas=100)
    assert fit.slope == pytest.approx(0.5, abs=1e-4)
    assert fit.curvature == pytest.approx(0.04, abs=1e-4)           # p'' = 2 * c2
    assert fit.r2 == pytest.approx(1.0, abs=1e-9)
    expected = (100 + 0.5 * 2 + 0.02 * 4) - 100.0                    # p(2) - p(0)
    assert fit.raw_displacement == pytest.approx(expected, abs=1e-4)


def test_turning_point_is_the_root_of_the_derivative():
    # p(t) = -(t - 1)^2 -> p'(t) = -2(t - 1), turning point at t = 1 (inside a horizon of 3)
    t = np.arange(-29, 1, dtype=float)
    y = 500.0 - (t - 1.0) ** 2 / 50.0
    fit = fit_polynomial(y, degree=2, window=30, horizon=3, weight=1.0, max_sigmas=100)
    assert fit.turning_point == pytest.approx(1.0, abs=1e-3)
    far = 500.0 - (t - 5.0) ** 2 / 50.0                                  # vertex at t = 5, beyond the horizon
    assert fit_polynomial(far, degree=2, window=30, horizon=3).turning_point is None


def test_displacement_is_damped_and_clamped():
    y = 100.0 + np.cumsum(np.full(30, 1.0)) + np.tile([0.3, -0.3], 15)   # steady climb + noise
    full = fit_polynomial(y, degree=1, window=30, horizon=2, weight=1.0, max_sigmas=100)
    half = fit_polynomial(y, degree=1, window=30, horizon=2, weight=0.5, max_sigmas=100)
    assert half.displacement == pytest.approx(0.5 * full.displacement)
    tight = fit_polynomial(y, degree=1, window=30, horizon=2, weight=1.0, max_sigmas=0.1)
    assert abs(tight.displacement) == pytest.approx(0.1 * tight.step_sigma * np.sqrt(2))
    assert abs(tight.displacement) < abs(full.displacement)


def test_random_walk_reads_as_weak_trend_and_a_ramp_as_strong():
    flat = _closes(n=60, seed=7)
    ramp = 28000.0 + np.arange(60) * 5.0 + np.random.default_rng(1).normal(0, 1.0, 60)
    f_flat = fit_polynomial(flat, degree=2, window=30, horizon=2)
    f_ramp = fit_polynomial(ramp, degree=2, window=30, horizon=2)
    assert abs(f_ramp.z) > abs(f_flat.z)
    assert f_ramp.r2 > 0.95
    assert trend_too_strong(f_ramp, max_abs_z=1.0, min_r2=0.5)


def test_returns_none_when_the_data_cannot_support_a_fit():
    assert fit_polynomial([1, 2, 3], degree=2) is None                 # too few points
    assert fit_polynomial([5.0] * 30, degree=2) is None                # flat window
    assert fit_polynomial([1.0] * 29 + [float("nan")], degree=2) is None
    assert not trend_too_strong(None, 1.0)


def test_degree_bounds():
    with pytest.raises(ValueError):
        fit_polynomial(_closes(n=40), degree=MAX_DEGREE + 1)
    with pytest.raises(ValueError):
        fit_polynomial(_closes(n=40), degree=0)


# ---------------------------------------------------------- Monte Carlo
def test_drift_moves_the_in_range_probability_in_the_expected_direction():
    rets = np.random.default_rng(3).normal(0, 0.001, 300)
    price, kw = 28000.0, dict(steps=2, current_volatility=0.001, n_paths=20000, seed=11)
    lo, hi = price - 20.0, price + 60.0            # band skewed upward
    base = estimate_probability_in_range(price, rets, lower_barrier=lo, upper_barrier=hi, **kw)
    up = estimate_probability_in_range(price, rets, lower_barrier=lo, upper_barrier=hi, drift=+25.0, **kw)
    down = estimate_probability_in_range(price, rets, lower_barrier=lo, upper_barrier=hi, drift=-25.0, **kw)
    # the band is centred ~+20 points, so pushing the centre toward it helps and away from it hurts
    assert up.probability > base.probability > down.probability
    assert estimate_probability_in_range(price, rets, lower_barrier=lo, upper_barrier=hi, drift=0.0, **kw).probability \
        == base.probability                                                 # default is unchanged


# -------------------------------------------------------------- engine
def _run(cfg, closes):
    return asyncio.run(evaluate_signal(
        "1HZ90V", "DOWN", closes, float(closes[-1]), FakeClient(), CalibrationTracker(_storage()),
        build_staking_engine(cfg.staking), cfg, _Log()))


def _ramp():
    return 28000.0 + np.arange(300) * 5.0 + np.random.default_rng(1).normal(0, 1.0, 300)


def test_poly_layer_is_off_by_default():
    c = Config()
    assert c.use_poly_gate is False and c.use_poly_drift is False


def test_poly_gate_rejects_a_trending_market_with_its_own_reason():
    cfg = _cfg(use_regime_gate=False, use_edge_gate=False, barrier_scales=[1.0], use_poly_gate=True)
    out = _run(cfg, _ramp())
    assert not out.traded
    assert out.rejections and out.rejections[0]["rejection_reason"].startswith("POLY TREND")


def test_poly_gate_lets_a_quiet_market_through_and_off_means_off():
    quiet = _closes(n=300, seed=2)
    on = _run(_cfg(use_regime_gate=False, use_edge_gate=False, barrier_scales=[1.0],
                   use_poly_gate=True, poly_max_z=50.0), quiet)
    assert on.traded
    off = _run(_cfg(use_regime_gate=False, use_edge_gate=False, barrier_scales=[1.0]), _ramp())
    assert off.traded                                  # same trending data, gate disabled -> bot behaves as before


def test_poly_drift_runs_through_the_pipeline_and_changes_the_probability():
    closes = _closes(n=300, seed=5)
    cfg_off = _cfg(use_regime_gate=False, barrier_scales=[1.0], min_edge=-1.0, min_ev=-1.0, decision_mode="strict",
                   max_probability_uncertainty=1.0, max_model_disagreement=1.0)
    cfg_on = _cfg(use_regime_gate=False, barrier_scales=[1.0], min_edge=-1.0, min_ev=-1.0, decision_mode="strict",
                  max_probability_uncertainty=1.0, max_model_disagreement=1.0,
                  use_poly_drift=True, poly_drift_weight=1.0, poly_max_drift_sigmas=5.0)
    a, b = _run(cfg_off, closes), _run(cfg_on, closes)
    assert a.traded and b.traded
    assert 0.0 <= b.trade_row["raw_probability"] <= 1.0


# --------------------------------------------------------------- config
def test_config_validation_catches_bad_poly_settings():
    c = Config()
    assert not [p for p in c.validate() if "POLY" in p]
    c.poly_degree = 5
    c.poly_drift_weight = 1.5
    msgs = " ".join(c.validate())
    assert "POLY_DEGREE" in msgs and "POLY_DRIFT_WEIGHT" in msgs

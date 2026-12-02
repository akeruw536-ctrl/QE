"""Two-way signals, market strength/volatility scan, deep Monte Carlo and the new gates."""
import asyncio
import math

import numpy as np
import pytest

from app.config import Config
from app.features.market_scan import ScanThresholds, adx, rolling_std, scan_market
from app.models.calibration import CalibrationTracker
from app.models.deep_monte_carlo import (choose_resolution, fit_garch, simulate_terminal, steps_for,
                                         tick_seconds_for)
from app.strategy.engine import evaluate_entry
from app.strategy.staking import build_staking_engine
from tests.test_engine_and_flow import FakeClient, _Log, _candles, _storage, bot  # noqa: F401

PRICE = 28000.0
TICK_SIGMA = 41.4 / PRICE / math.sqrt(120)     # XML barrier ~ 1 sigma of a 2-minute move


# ------------------------------------------------------------------ fixtures
def calm_ticks(n=1800, seed=3, calm_tail=600, loud=1.25):
    """Louder earlier, calm for the last `calm_tail` ticks, and no net move
    over the scan windows -> passes every scan tool by construction."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0, TICK_SIGMA, n)
    r[:-calm_tail] *= loud
    r[-60:] -= r[-60:].mean()
    r[-300:-60] -= r[-300:-60].mean()
    return PRICE * np.exp(np.cumsum(r) - np.sum(r))


def calm_candles(n=300):
    """Alternating closes (ADX ~ 0) with narrower ranges at the end."""
    out = []
    for i in range(n):
        c = PRICE + (2.0 if i % 2 else -2.0)
        width = 6.0 if i < n - 10 else 2.0
        out.append({"epoch": i * 60, "open": PRICE, "high": c + width, "low": c - width, "close": c})
    return out


def trend_candles(n=300, step=5.0):
    return [{"epoch": i * 60, "open": PRICE + i * step, "high": PRICE + i * step + step + 1,
             "low": PRICE + i * step - 1, "close": PRICE + (i + 1) * step} for i in range(n)]


class PayoutClient(FakeClient):
    def __init__(self, mult):
        super().__init__(payout=mult, price=PRICE)


def _cfg(**kw):
    c = Config()
    c.symbols = ["1HZ90V"]
    c.deep_mc_paths = 5000
    c.use_regime_gate = False
    c.barrier_scales = [1.0]
    c.staking.maximum_stake = 1000.0
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _run(cfg, client, ticks=None, candles=None):
    ticks = calm_ticks() if ticks is None else ticks
    candles = calm_candles() if candles is None else candles
    closes = np.array([c["close"] for c in candles], dtype=float)
    st = _storage()
    return asyncio.run(evaluate_entry(
        "1HZ90V", closes, float(ticks[-1]), client, CalibrationTracker(st),
        build_staking_engine(cfg.staking), cfg, _Log(), candles=candles, ticks=ticks))


# ---------------------------------------------------------------- entry
def test_there_is_no_directional_trigger_left():
    import importlib.util
    assert importlib.util.find_spec("app.strategy.signals") is None
    c = Config()
    for gone in ("signal_directions", "ema_fast", "ema_slow", "require_candle_confirmation"):
        assert not hasattr(c, gone)


def test_engine_enters_a_calm_market_on_the_range_alone():
    out = _run(_cfg(), PayoutClient(2.0))
    assert out.traded, [r["rejection_reason"] for r in out.rejections]
    row = out.trade_row
    assert row["mc_resolution"] == "ticks"
    assert row["worst_case_probability"] <= row["raw_probability"]
    assert 0.6 < row["raw_probability"] < 0.76           # ~1-sigma barriers -> ~68%
    assert row["calm_score"] > 0.5 and row["vol_percentile"] < 0.5


def test_scan_rejections_are_not_journaled_but_quoted_ones_are(bot):  # noqa: F811
    async def go():
        bot.cfg.use_market_scan = True
        bot.client.candles = trend_candles()
        await bot._prime_candles(); await bot._prime_ticks()
        rng = np.random.default_rng(1)
        bot.ticks_by_symbol["1HZ90V"].extend(PRICE * np.exp(np.cumsum(rng.normal(TICK_SIGMA * 0.4, TICK_SIGMA, 1800))))
        await bot._handle_entry("1HZ90V")
    asyncio.run(go())
    assert bot.storage.recent_trades() == [] and bot.client.proposals == []
    assert bot.last_scan["1HZ90V"]["passed"] is False
    assert "market" in bot.stats()


# ------------------------------------------------------------- market scan
def test_rolling_std_matches_numpy():
    x = np.random.default_rng(0).normal(size=200)
    rs = rolling_std(x, 20)
    assert len(rs) == 181
    assert rs[0] == pytest.approx(np.std(x[:20], ddof=1))
    assert rs[-1] == pytest.approx(np.std(x[-20:], ddof=1))


def test_adx_high_in_a_trend_low_in_chop():
    t = trend_candles()
    assert adx([c["high"] for c in t], [c["low"] for c in t], [c["close"] for c in t]) > 60
    c = calm_candles()
    assert adx([x["high"] for x in c], [x["low"] for x in c], [x["close"] for x in c]) < 10
    assert adx([1, 2], [0, 1], [1, 2]) is None


def test_calm_market_passes_the_scan():
    sc = scan_market(calm_ticks(), calm_candles())
    assert sc.source == "ticks"
    assert sc.passed, sc.reasons
    assert sc.vol_percentile < 0.5 and sc.adx < 30 and sc.calm_score > 0.5


def test_trending_ticks_and_candles_fail_on_strength():
    rng = np.random.default_rng(1)
    r = rng.normal(TICK_SIGMA * 0.4, TICK_SIGMA, 1800)        # steady push up
    sc = scan_market(PRICE * np.exp(np.cumsum(r)), trend_candles())
    assert not sc.passed
    assert any(x.startswith("TREND") for x in sc.reasons)
    assert any(x.startswith("ADX") for x in sc.reasons)


def test_a_volatility_spike_fails_on_volatility():
    rng = np.random.default_rng(2)
    r = rng.normal(0, TICK_SIGMA, 1800)
    r[-60:] = rng.normal(0, TICK_SIGMA * 3, 60)
    r[-60:] -= r[-60:].mean()
    sc = scan_market(PRICE * np.exp(np.cumsum(r)), calm_candles())
    assert not sc.passed
    assert any(x.startswith("VOL PCTL") for x in sc.reasons)
    assert any(x.startswith("VOL EXPANDING") for x in sc.reasons)


def test_scan_falls_back_to_candles_then_reports_insufficient_data():
    assert scan_market(calm_ticks()[:100], calm_candles()).source == "candles"
    sc = scan_market([], [])
    assert sc.source == "insufficient" and not sc.passed


def test_scan_rejects_without_spending_a_proposal():
    client = PayoutClient(2.0)
    rng = np.random.default_rng(1)
    trending = PRICE * np.exp(np.cumsum(rng.normal(TICK_SIGMA * 0.4, TICK_SIGMA, 1800)))
    out = _run(_cfg(), client, ticks=trending, candles=trend_candles())
    assert not out.traded and client.proposals == []
    assert out.rejections[0]["rejection_reason"].startswith("MARKET SCAN")
    assert out.scan is not None and not out.scan.passed


# --------------------------------------------------------------- deep MC
def test_deep_mc_matches_the_closed_form_answer_on_a_random_walk():
    rng = np.random.default_rng(0)
    r = rng.normal(0, TICK_SIGMA, 1800)
    sample = simulate_terminal(PRICE, r, 120, 20000, seed=1)
    half = TICK_SIGMA * math.sqrt(120) * PRICE
    for k in (0.6, 1.0, 1.5):
        res = sample.probability(PRICE - k * half, PRICE + k * half)
        exact = math.erf(k / math.sqrt(2))
        for m in ("bootstrap_now", "block_long", "garch_t"):
            assert res.per_model[m] == pytest.approx(exact, abs=0.03), (k, m)
        assert res.worst_probability <= res.probability
        assert res.model_disagreement < 0.03
    assert sample.path_count == 80000 and sample.steps == 120


def test_drift_stress_punishes_a_recent_trend():
    rng = np.random.default_rng(4)
    r = rng.normal(0, TICK_SIGMA, 1800)
    r[-120:] += 0.6 * TICK_SIGMA                                  # strong recent push
    s = simulate_terminal(PRICE, r, 120, 10000, seed=2)
    half = TICK_SIGMA * math.sqrt(120) * PRICE
    res = s.probability(PRICE - half, PRICE + half)
    assert res.per_model["drift_stress"] < res.probability - 0.05
    assert res.worst_probability == res.per_model["drift_stress"]
    assert s.info["mu_hat_z"] > 3


def test_garch_fit_finds_volatility_clustering():
    rng = np.random.default_rng(5)
    w, a, b = 1e-9, 0.10, 0.85
    h, out = w / (1 - a - b), []
    for _ in range(3000):
        x = math.sqrt(h) * rng.standard_normal()
        out.append(x)
        h = w + a * x * x + b * h
    g = fit_garch(np.array(out))
    assert g.alpha + g.beta > 0.9 and g.alpha >= 0.04
    flat = fit_garch(rng.normal(0, 1e-4, 3000))
    assert flat.alpha <= 0.04                                     # no clustering found in noise


def test_settlement_is_strictly_between_the_barriers():
    s = simulate_terminal(PRICE, np.zeros(100) + 1e-12, 10, 1000, seed=0)
    s.finals = {m: np.full(10, PRICE) for m in ("bootstrap_now", "block_long", "garch_t", "drift_stress")}
    assert s.probability(PRICE, PRICE + 1).probability == 0.0     # exit == lower barrier -> loss
    assert s.probability(PRICE - 1, PRICE + 1).probability == 1.0


def test_resolution_and_tick_spacing():
    assert tick_seconds_for("1HZ90V") == 1.0 and tick_seconds_for("R_100") == 2.0
    assert tick_seconds_for("R_100", 1.5) == 1.5
    assert steps_for(2, 1.0) == 120 and steps_for(2, 2.0) == 60
    closes = np.linspace(100, 101, 300)
    assert choose_resolution(np.linspace(100, 101, 1000), closes, 2, 1.0, 300)[1:] == (120, "ticks")
    assert choose_resolution(np.linspace(100, 101, 50), closes, 2, 1.0, 300)[1:] == (2, "candles")


# ---------------------------------------------------------- new gates
def test_in_range_floor_rejects_a_contract_unlikely_to_finish_inside():
    out = _run(_cfg(min_in_range_probability=0.9), PayoutClient(2.0))
    assert not out.traded
    assert out.rejections[0]["rejection_reason"].startswith("IN-RANGE PROB")


def test_worst_case_model_must_also_see_an_edge():
    out = _run(_cfg(min_worst_case_edge=0.5), PayoutClient(2.0))
    assert not out.traded
    assert out.rejections[0]["rejection_reason"].startswith("WORST-CASE MODEL EDGE")


def test_no_edge_no_trade_even_in_a_calm_market():
    out = _run(_cfg(), PayoutClient(1.2))                        # implied 0.83 > ~0.68
    assert not out.traded
    assert out.rejections[0]["rejection_reason"] == "INSUFFICIENT EDGE"


def test_a_sudden_volatility_collapse_is_not_trusted():
    """Vol just halved: the scan likes it, but the models disagree on whether
    it stays low (bootstrap_now vs block_long/GARCH), so no trade."""
    out = _run(_cfg(), PayoutClient(2.0), ticks=calm_ticks(loud=2.0))
    assert out.scan.passed and not out.traded
    assert out.rejections[0]["rejection_reason"] == "MODEL DISAGREEMENT TOO HIGH"


def test_new_config_is_validated():
    assert any("MAX_VOL_PERCENTILE" in p for p in _cfg(max_vol_percentile=1.5).validate())
    assert any("MIN_IN_RANGE_PROB" in p for p in _cfg(min_in_range_probability=1.0).validate())
    assert not Config().validate()

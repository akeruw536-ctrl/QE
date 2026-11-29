"""The robust probability model: estimator, predictive probability, scheduled jumps, engine behaviour."""
import asyncio
import calendar
import math

import numpy as np
import pytest

from app.config import Config
from app.models.calibration import CalibrationTracker
from app.models.robust_probability import (
    SigmaEstimate, estimate_sigma, norm_cdf, parse_jump_times, prob_inside, spans_scheduled_jump,
)
from app.strategy.engine import evaluate_signal
from app.strategy.staking import build_staking_engine
from tests.test_engine_and_flow import FakeClient, _cfg, _Log, _storage

SIGMA = 0.000137


def _walk(n=2000, price=9500.0, sigma=SIGMA, seed=0):
    rng = np.random.default_rng(seed)
    return price * np.exp(np.cumsum(rng.normal(0, sigma, n)))


# ------------------------------------------------------------ estimator
def test_sigma_estimate_is_accurate_and_reports_its_uncertainty():
    r = np.random.default_rng(1).normal(0, SIGMA, 2000)
    e = estimate_sigma(r)
    assert e.sigma == pytest.approx(SIGMA, rel=0.05)
    assert e.rel_sd == pytest.approx(math.sqrt(1 / (2 * 2000) + 0.02 ** 2), rel=0.15)
    assert estimate_sigma(r[:30]) is None                       # too little data -> no estimate


def test_scheduled_jumps_are_trimmed_and_cannot_inflate_sigma():
    r = np.random.default_rng(2).normal(0, 0.002, 2000)
    clean = estimate_sigma(r).sigma
    r[[300, 1700]] = [0.15, -0.12]                               # RDBEAR-style midnight jumps
    dirty = estimate_sigma(r)
    assert dirty.n_trimmed >= 2
    assert dirty.sigma == pytest.approx(clean, rel=0.02)
    assert np.max(np.abs(dirty.pool)) < 0.02                     # the pool is jump-free too
    assert float(np.std(r)) > 2 * clean                          # (a plain std would be badly inflated)


# ----------------------------------------------------------- probability
def test_probability_matches_the_exact_gaussian_when_sigma_is_known():
    sig = SigmaEstimate(0.001, 1e-9, 5000, 0, 0.0, np.array([]))
    pe = prob_inside(sig, -40.0, 50.0, 28000.0, 2)
    a, b = math.log1p(-40 / 28000), math.log1p(50 / 28000)
    s = 0.001 * math.sqrt(2)
    exact = float(norm_cdf(b / s)[0] - norm_cdf(a / s)[0])
    assert pe.p == pytest.approx(exact, abs=1e-6) and pe.sd < 1e-6


def test_uncertainty_lowers_confidence_but_never_exceeds_the_plain_estimate_for_a_wide_band():
    tight = SigmaEstimate(0.001, 0.01, 2000, 0, 0.0, np.array([]))
    loose = SigmaEstimate(0.001, 0.15, 30, 0, 0.0, np.array([]))
    a = prob_inside(tight, -35.0, 35.0, 28000.0, 2)
    b = prob_inside(loose, -35.0, 35.0, 28000.0, 2)
    assert b.sd > 10 * a.sd
    assert b.lower(1.645) < a.lower(1.645)                       # less data -> a lower bound further below p


def test_wider_barrier_means_higher_probability_and_drift_moves_it_the_right_way():
    sig = SigmaEstimate(0.001, 0.02, 2000, 0, 0.0, np.array([]))
    narrow = prob_inside(sig, -20.0, 20.0, 28000.0, 2).p
    wide = prob_inside(sig, -60.0, 60.0, 28000.0, 2).p
    assert 0 < narrow < wide < 1
    skewed = (-10.0, 70.0)                                        # band centred above the price
    base = prob_inside(sig, *skewed, 28000.0, 2).p
    up = prob_inside(sig, *skewed, 28000.0, 2, drift_total=+30 / 28000).p
    down = prob_inside(sig, *skewed, 28000.0, 2, drift_total=-30 / 28000).p
    assert up > base > down


def test_degenerate_inputs_are_safe():
    sig = SigmaEstimate(0.001, 0.02, 2000, 0, 0.0, np.array([]))
    assert prob_inside(sig, 5.0, 10.0, 100.0, 2).p == 0.0        # lower offset must be negative
    assert prob_inside(sig, -5.0, 10.0, 0.0, 2).p == 0.0
    assert prob_inside(sig, -5.0, 10.0, 100.0, 0).p == 0.0


# --------------------------------------------------------- jump schedule
def test_jump_schedule_parsing_and_detection():
    j = parse_jump_times("RDBEAR:00:00, RDBULL:00:00,RDBEAR:12:30")
    assert j == {"RDBEAR": [0, 45000], "RDBULL": [0]}
    with pytest.raises(ValueError):
        parse_jump_times("RDBEAR:25:00")
    with pytest.raises(ValueError):
        parse_jump_times("RDBEAR")
    t = calendar.timegm((2026, 11, 28, 23, 58, 30))
    assert spans_scheduled_jump("RDBEAR", j, t, 2) == "00:00 UTC"         # 23:58:30 + 2 min crosses midnight
    assert spans_scheduled_jump("RDBEAR", j, t - 3600, 2) is None
    assert spans_scheduled_jump("1HZ10V", j, t, 2) is None                # other symbols have no schedule
    assert spans_scheduled_jump("RDBEAR", j, calendar.timegm((2026, 11, 29, 0, 0, 30)), 2) == "00:00 UTC"  # guard after


# ---------------------------------------------------------------- engine
def _run(cfg, closes, price=None, payout=1.95, symbol="1HZ10V"):
    client = FakeClient(payout=payout, price=price or float(closes[-1]))
    out = asyncio.run(evaluate_signal(
        symbol, "DOWN", closes, float(closes[-1]), client, CalibrationTracker(_storage()),
        build_staking_engine(cfg.staking), cfg, _Log()))
    return out, client


def _robust_cfg(**kw):
    kw.setdefault("use_regime_gate", False)
    kw.setdefault("decision_mode", "strict")      # the strict tests below; active mode has its own tests
    kw.setdefault("barrier_scales", [1.0])
    kw.setdefault("fixed_barriers", {"1HZ10V": (1.77, 1.77), "RDBEAR": (1.77, 1.77)})
    return _cfg(**kw)


def test_robust_is_the_default_and_validates():
    c = Config()
    assert c.probability_model == "robust" and not c.validate()
    c.probability_model = "magic"; c.jump_times_raw = "RDBEAR:99:00"
    msg = " ".join(c.validate())
    assert "PROBABILITY_MODEL" in msg and "JUMP_TIMES_UTC" in msg


def test_a_fairly_priced_contract_is_not_bought_because_the_edge_is_not_real():
    # Deriv quotes ~ the true probability; the robust model sees no edge beyond its own uncertainty -> no trade.
    closes = _walk(2000, seed=3)
    sig = estimate_sigma(np.diff(np.log(closes)))
    true_p = prob_inside(sig, -1.77, 1.77, float(closes[-1]), 2).p
    out, _ = _run(_robust_cfg(), closes, payout=1.0 / (true_p + 0.005))
    assert not out.traded
    assert out.rejections and out.rejections[0]["rejection_reason"] in ("INSUFFICIENT EDGE", "NEGATIVE OR INSUFFICIENT EV")


def test_a_genuinely_mispriced_contract_is_still_bought():
    closes = _walk(2000, seed=3)
    sig = estimate_sigma(np.diff(np.log(closes)))
    true_p = prob_inside(sig, -1.77, 1.77, float(closes[-1]), 2).p
    out, _ = _run(_robust_cfg(), closes, payout=1.0 / (true_p - 0.15))     # Deriv charges 15 pts too little
    assert out.traded and out.trade_row["model_version"] == "qe-v2-robust"
    assert out.trade_row["raw_probability"] == pytest.approx(true_p, abs=1e-6)
    assert out.trade_row["calibrated_probability"] == pytest.approx(true_p, abs=1e-6)   # no stale-bucket distortion


def test_low_noisy_volatility_no_longer_fools_the_model():
    # the last 20 candles are artificially calm (the old model's trap): the long-window sigma is unchanged
    closes = _walk(2000, seed=4)
    calm = closes.copy()
    calm[-21:] = calm[-21] * np.exp(np.cumsum(np.random.default_rng(9).normal(0, SIGMA * 0.4, 21)))
    a, _ = _run(_robust_cfg(use_edge_gate=False), closes, payout=1.8)
    b, _ = _run(_robust_cfg(use_edge_gate=False), calm, payout=1.8)
    assert a.traded and b.traded
    assert b.trade_row["raw_probability"] == pytest.approx(a.trade_row["raw_probability"], abs=0.02)
    old, _ = _run(_robust_cfg(use_edge_gate=False, probability_model="bootstrap"), calm, payout=1.8)
    assert old.trade_row["raw_probability"] > b.trade_row["raw_probability"] + 0.05     # the old model over-reacted


def test_contract_spanning_midnight_is_blocked_on_rdbear_only(monkeypatch):
    t = calendar.timegm((2026, 11, 28, 23, 59, 0))
    monkeypatch.setattr("app.strategy.engine.time.time", lambda: t)
    closes = _walk(2000, price=1000.0, sigma=0.002, seed=5)
    cfg = _robust_cfg(use_edge_gate=False, fixed_barriers={"RDBEAR": (2.0, 2.0), "1HZ10V": (2.0, 2.0)})
    out, client = _run(cfg, closes, payout=1.8, symbol="RDBEAR")
    assert not out.traded and out.rejections[0]["rejection_reason"].startswith("SPANS SCHEDULED JUMP")
    assert client.proposals == []                                          # blocked before any proposal is requested
    ok, _ = _run(cfg, closes, payout=1.8, symbol="1HZ10V")
    assert ok.traded


def test_not_enough_history_means_no_trade_not_a_guess():
    out, _ = _run(_robust_cfg(), _walk(100, seed=6), payout=1.8)
    assert not out.traded and out.rejections == []


# ------------------------------------------------------------ active mode
def _true_p(closes, lo=-1.77, hi=1.77):
    sig = estimate_sigma(np.diff(np.log(closes)))
    return prob_inside(sig, lo, hi, float(closes[-1]), 2).p


def test_active_mode_trades_a_contract_with_a_normal_margin():
    closes = _walk(2000, seed=3)
    p = _true_p(closes)
    cost = 0.02                                                  # Deriv's usual ~2 % margin
    out, _ = _run(_robust_cfg(decision_mode="active"), closes, payout=(1 - cost) / p)
    assert out.traded and out.trade_row["model_version"] == "qe-v2-robust"
    assert out.trade_row["expected_value"] == pytest.approx(-cost, abs=0.01)       # (payout is rounded to cents) honest: the cost is logged as negative EV


def test_active_mode_refuses_an_unusually_expensive_contract():
    closes = _walk(2000, seed=3)
    p = _true_p(closes)
    out, _ = _run(_robust_cfg(decision_mode="active", max_cost=0.04), closes, payout=(1 - 0.08) / p)   # 8 % cost
    assert not out.traded
    assert out.rejections[0]["rejection_reason"] == "NEGATIVE OR INSUFFICIENT EV"
    ok, _ = _run(_robust_cfg(decision_mode="active", max_cost=0.10), closes, payout=(1 - 0.08) / p)
    assert ok.traded                                              # the threshold is the user's to set


def test_active_mode_picks_the_cheapest_width_not_the_highest_claimed_edge():
    closes = _walk(2000, seed=3)

    class Flat(FakeClient):                                      # Deriv-like: same payout multiplier for every width
        async def request_proposal(self, symbol, duration_minutes, stake, lower_barrier, upper_barrier, currency="USD"):
            self.proposals.append((symbol, duration_minutes, stake, lower_barrier, upper_barrier))
            return {"id": f"P{len(self.proposals)}", "payout": round(stake * 1.95, 2), "spot": self.price}
    client = Flat(price=float(closes[-1]))
    cfg = _robust_cfg(decision_mode="active", max_cost=0.5, barrier_scales=[0.6, 1.0, 1.5, 2.0])
    cfg.fixed_barriers = {"1HZ10V": (1.77, 1.77)}
    out = asyncio.run(evaluate_signal("1HZ10V", "DOWN", closes, float(closes[-1]), client, CalibrationTracker(_storage()),
                                      build_staking_engine(cfg.staking), cfg, _Log()))
    assert out.traded
    widths = [abs(up - lo) for _, _, _, lo, up in client.proposals]
    chosen = out.trade_row["upper_barrier"] - out.trade_row["lower_barrier"]
    assert chosen == pytest.approx(max(widths), abs=0.02)         # same price, wider band = higher p = best EV


def test_active_mode_still_blocks_the_midnight_jump(monkeypatch):
    t = calendar.timegm((2026, 11, 28, 23, 59, 0))
    monkeypatch.setattr("app.strategy.engine.time.time", lambda: t)
    closes = _walk(2000, price=1000.0, sigma=0.002, seed=5)
    cfg = _robust_cfg(decision_mode="active", fixed_barriers={"RDBEAR": (2.0, 2.0)})
    out, _ = _run(cfg, closes, payout=1.9, symbol="RDBEAR")
    assert not out.traded and out.rejections[0]["rejection_reason"].startswith("SPANS SCHEDULED JUMP")


def test_new_modes_default_and_validate():
    c = Config()
    assert (c.decision_mode, c.signal_mode, c.max_cost) == ("active", "ema", 0.04) and not c.validate()
    c.decision_mode, c.signal_mode, c.quote_scan_seconds = "x", "y", 1
    msg = " ".join(c.validate())
    assert "DECISION_MODE" in msg and "SIGNAL_MODE" in msg and "QUOTE_SCAN_SECONDS" in msg


# ------------------------------------------------------- target barriers
def test_target_barriers_reach_their_conservative_probability_and_are_ordered():
    from app.strategy.barriers import target_barriers
    sig = estimate_sigma(np.diff(np.log(_walk(2000, seed=7))))
    price = 9500.0
    ch = target_barriers(sig, price, 2, [0.80, 0.85, 0.90], 1.645)
    assert [c.scale for c in ch] == [0.80, 0.85, 0.90]
    widths = [c.upper_offset for c in ch]
    assert widths == sorted(widths) and all(c.lower_offset == -c.upper_offset for c in ch)
    for c in ch:
        pe = prob_inside(sig, c.lower_offset, c.upper_offset, price, 2)
        assert pe.lower(1.645) >= c.scale - 1e-3                 # rounding went UP, never below the target
        assert pe.p > c.scale                                      # the point estimate is above the conservative target


def test_target_barriers_hit_their_win_rate_in_a_simulated_market():
    from app.strategy.barriers import target_barriers
    rng = np.random.default_rng(21)
    hits = {0.8: [], 0.9: []}
    for _ in range(3000):
        c = 9500.0 * np.exp(np.cumsum(rng.normal(0, SIGMA, 2002)))
        sig = estimate_sigma(np.diff(np.log(c[:2000])))
        for ch in target_barriers(sig, float(c[1999]), 2, [0.8, 0.9], 1.645):
            hits[ch.scale].append(c[1999] + ch.lower_offset <= c[2001] <= c[1999] + ch.upper_offset)
    assert np.mean(hits[0.8]) >= 0.79 and np.mean(hits[0.9]) >= 0.89     # at or above target within sampling noise (the cautious side)


def test_target_mode_in_the_engine_buys_the_highest_probability_width():
    closes = _walk(2000, seed=8)
    cfg = _robust_cfg(decision_mode="active", max_cost=0.5, barrier_mode="target",
                      target_win_probs=[0.80, 0.90, 0.95], barrier_selection="winprob")
    out, client = _run(cfg, closes, payout=1.2)
    assert out.traded
    assert len(client.proposals) == 3                              # all three target widths were quoted
    assert out.trade_row["raw_probability"] >= 0.95                # the 95 % width won on probability


# ----------------------------------------------------------- break guard
def test_break_guard_is_quiet_in_a_calm_market_and_fires_on_a_real_break():
    from app.models.robust_probability import vol_break
    r = np.random.default_rng(5).normal(0, SIGMA, 3000)
    fired = sum(vol_break(r[i - 30:i], SIGMA) is not None for i in range(30, 3000))
    assert fired / 2970 < 0.002                                   # ~ once in a thousand candles at most
    broken = r[:30].copy(); broken[-12:] *= 3.0                   # volatility triples for 12 candles
    assert vol_break(broken, SIGMA).startswith("variance")
    spike = r[:30].copy(); spike[-3] = 9 * SIGMA
    assert vol_break(spike, SIGMA).startswith("move of")


def test_break_guard_ignores_the_scheduled_midnight_candle():
    from app.models.robust_probability import scheduled_jump_mask, vol_break
    jumps = parse_jump_times("RDBEAR:00:00")
    now = calendar.timegm((2026, 11, 29, 0, 10, 30))               # 10 minutes after midnight
    r = np.random.default_rng(6).normal(0, 0.002, 30)
    r[-11] = 0.15                                                  # the midnight candle
    assert vol_break(r, 0.002) is not None                         # unmasked it would halt trading for 30 minutes
    mask = scheduled_jump_mask("RDBEAR", jumps, now, 30)
    assert mask.sum() >= 1 and mask[-11]
    assert vol_break(r, 0.002, ignore=mask) is None
    assert not scheduled_jump_mask("1HZ10V", jumps, now, 30).any()


def test_engine_stops_when_volatility_has_just_broken():
    closes = _walk(2000, seed=9)
    broken = closes.copy()
    rng = np.random.default_rng(1)
    broken[-15:] = broken[-16] * np.exp(np.cumsum(rng.normal(0, SIGMA * 4, 15)))
    out, client = _run(_robust_cfg(decision_mode="active", max_cost=0.5), broken, payout=1.9)
    assert not out.traded and out.rejections[0]["rejection_reason"].startswith("VOLATILITY BREAK")
    assert client.proposals == []
    off, _ = _run(_robust_cfg(decision_mode="active", max_cost=0.5, use_break_guard=False), broken, payout=1.9)
    assert off.traded


# --------------------------------------------------------------- staking
def test_fractional_staking_shrinks_after_losses_and_respects_floor_and_cap():
    cfg = Config().staking
    cfg.mode, cfg.fraction, cfg.minimum_stake, cfg.maximum_stake = "fractional", 0.02, 0.35, 5.0
    st = build_staking_engine(cfg)
    assert st.stake_for(balance=100.0) == 2.0
    assert st.stake_for(consecutive_losses=6, balance=80.0) == 1.6          # no martingale: stake follows the balance down
    assert st.stake_for(balance=5.0) == 0.35                                  # floor
    assert st.stake_for(balance=10_000.0) == 5.0                              # cap
    assert st.stake_for() == 0.6                                              # unknown balance -> ASSUMED_BALANCE (30)


def test_account_survives_a_long_run_of_losses_under_fractional_staking_but_not_the_ladder():
    cfg = Config().staking
    cfg.mode, cfg.fraction = "fractional", 0.02
    frac = build_staking_engine(cfg)
    bal = 30.0
    for _ in range(20):
        bal -= frac.stake_for(balance=bal)
    assert bal > 19.5                                                           # 20 straight losses cost ~33 %, not 100 %
    lad = Config().staking
    lad.mode, lad.first_stake, lad.maximum_stake = "xml_martingale", 0.71, 100.0
    ladder = build_staking_engine(lad)
    assert sum(ladder.stake_for(consecutive_losses=k) for k in range(6)) > 30.0   # the ladder alone burns a $30 account in 6 losses


def test_new_risk_settings_validate():
    c = Config()
    c.barrier_mode, c.barrier_selection, c.target_win_probs = "target", "winprob", [0.8, 0.9]
    c.staking.mode = "fractional"
    assert not c.validate()
    c.target_win_probs, c.break_window, c.max_loss_streak, c.staking.fraction = [1.2], 3, -1, 0.9
    msg = " ".join(c.validate())
    for key in ("TARGET_WIN_PROBS", "BREAK_WINDOW", "MAX_LOSS_STREAK", "STAKE_FRACTION"):
        assert key in msg

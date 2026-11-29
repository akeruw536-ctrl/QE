"""
Validate the probability model.

  python -I tools/validate_model.py journal trades.csv candles.csv
      Walk-forward on the real journal: for every trade, rebuild the model from the
      candles that existed BEFORE it and compare with what Deriv charged and what happened.

  python -I tools/validate_model.py simulate [n_signals] [deriv_margin, default 0.006; negative = Deriv underprices]
      A market where the true probability is known exactly (constant-sigma Gaussian
      walk, Deriv charging a small margin). Compares the OLD pipeline (20-candle vol +
      regime gate + bootstrap + max-edge pick) with the NEW one on the only thing that
      matters: the TRUE expected value of the trades each one takes.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.models.robust_probability import (  # noqa: E402
    estimate_sigma, norm_cdf, parse_jump_times, prob_inside, spans_scheduled_jump,
)

MIN_EDGE, CONF_Z, HIST = 0.02, 1.645, 2000


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _logistic(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(X.shape[1])
        b += np.linalg.solve(H, X.T @ (y - p))
    p = 1 / (1 + np.exp(-X @ b))
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))))
    return b, se


# --------------------------------------------------------------- journal
def journal(trades_csv, candles_csv):
    import pandas as pd
    tr = pd.read_csv(trades_csv)
    cd = pd.read_csv(candles_csv).sort_values(["symbol", "epoch"])
    ser = {s: (g.epoch.to_numpy(), g.close.to_numpy(float)) for s, g in cd.groupby("symbol")}
    jumps = parse_jump_times("RDBEAR:00:00,RDBULL:00:00")
    rows = []
    for r in tr.itertuples():
        if r.symbol not in ser:
            continue
        ep, cl = ser[r.symbol]
        i = int(np.searchsorted(ep + 60, r.opened_at, side="right")) - 1
        if i < 130:
            continue
        sig = estimate_sigma(np.diff(np.log(cl[max(0, i - HIST + 1): i + 1])))
        if sig is None:
            continue
        pe = prob_inside(sig, r.lower_barrier - r.entry_price, r.upper_barrier - r.entry_price,
                         r.entry_price, r.duration_minutes)
        rows.append(dict(symbol=r.symbol, win=int(r.result == "WIN"), implied=r.implied_probability,
                         pm=r.payout_multiplier, old_raw=r.raw_probability, old_cal=r.calibrated_probability,
                         p=pe.p, sd=pe.sd, lcb=pe.lower(CONF_Z), sigma=sig.sigma,
                         jump=bool(spans_scheduled_jump(r.symbol, jumps, r.opened_at, r.duration_minutes))))
    d = pd.DataFrame(rows)
    y = d.win.to_numpy()
    print(f"Walk-forward on {len(d)} of {len(tr)} journal trades (model built only from candles before each trade)\n")
    brier = lambda p: float(np.mean((np.asarray(p) - y) ** 2))
    ll = lambda p: float(-np.mean(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - np.asarray(p), 1e-4, 1))))
    print(f"{'probability source':<26}{'avg p':>8}{'Brier':>9}{'log-loss':>10}   (lower is better; actual win rate {y.mean():.3f})")
    for name, p in [("constant base rate", np.full(len(d), y.mean())), ("Deriv's price (implied)", d.implied.to_numpy()),
                    ("OLD bot, raw", d.old_raw.to_numpy()), ("OLD bot, calibrated", d.old_cal.to_numpy()),
                    ("NEW robust model", d.p.to_numpy())]:
        print(f"{name:<26}{np.mean(p):8.3f}{brier(p):9.4f}{ll(p):10.4f}")
    print("\nDoes the model add information beyond Deriv's price?  logistic: win ~ a + b*[logit(model)-logit(Deriv)] + c*logit(Deriv)")
    print("  b = 0: nothing added   b = 1: fully informative")
    for name, col in [("OLD bot, raw", "old_raw"), ("OLD bot, calibrated", "old_cal"), ("NEW robust model", "p")]:
        for sub, m in [("all", np.ones(len(d), bool)), ("1HZ10V", (d.symbol == "1HZ10V").to_numpy()), ("RDBEAR", (d.symbol == "RDBEAR").to_numpy())]:
            s = d[m]
            X = np.c_[np.ones(len(s)), _logit(s[col].to_numpy()) - _logit(s.implied.to_numpy()), _logit(s.implied.to_numpy())]
            b, se = _logistic(X, s.win.to_numpy().astype(float))
            print(f"  {name:<20}{sub:<8} b = {b[1]:+.2f} +- {se[1]:.2f}")
    print("\nWhat does Deriv charge?  (fair probability from the new model vs Deriv's implied)")
    for sym in ("1HZ10V", "RDBEAR"):
        s = d[d.symbol == sym]
        if len(s):
            print(f"  {sym}: new-model fair p {s.p.mean():.4f}  Deriv implied {s.implied.mean():.4f}  -> Deriv margin ~ {(s.implied.mean() - s.p.mean())*100:+.2f} pts"
                  f"   actual win {s.win.mean():.4f}")
    ok = (d.lcb - d.implied >= MIN_EDGE) & (d.lcb * d.pm - 1 >= 0) & (~d.jump)
    print(f"\nTrades the NEW gate would have accepted (lcb edge >= {MIN_EDGE}, EV >= 0, no jump): {int(ok.sum())} of {len(d)}")
    if ok.sum():
        a = d[ok]
        pl = np.where(a.win == 1, a.pm - 1, -1.0)
        print(f"  their win rate {a.win.mean():.3f} (Deriv implied {a.implied.mean():.3f}), unit P/L {pl.sum():+.2f}")
    rej = d[~ok]
    pl_r = np.where(rej.win == 1, rej.pm - 1, -1.0)
    print(f"  trades it would have SKIPPED: {len(rej)}, unit P/L they actually made {pl_r.sum():+.2f}  (stake 1 each)")
    print(f"  trades spanning a scheduled jump: {int(d.jump.sum())}")


# ------------------------------------------------------------ simulation
def simulate(n_signals=1200, seed=11, margin=0.006):
    from app.features.stats import detect_regime, log_returns, realized_volatility
    from app.models.monte_carlo import estimate_probability_in_range
    from app.strategy.filters import evaluate
    rng = np.random.default_rng(seed)
    SIGMA, PRICE, MARGIN, DUR = 0.000137, 9500.0, margin, 2
    scales = [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]
    base_half = 0.75 * SIGMA * math.sqrt(DUR) * PRICE
    ranges = {"LOW_VOLATILITY_RANGE", "NORMAL_RANGE", "VOLATILITY_CONTRACTION", "MEAN_REVERTING"}

    def true_p(off_lo, off_hi):
        a, b = math.log1p(off_lo / PRICE), math.log1p(off_hi / PRICE)
        s = SIGMA * math.sqrt(DUR)
        return float(norm_cdf(b / s)[0] - norm_cdf(a / s)[0])

    res = {"old": [], "new": []}
    gated = 0
    cover, n_cov = 0, 0
    for _ in range(n_signals):
        closes = PRICE * np.exp(np.cumsum(rng.normal(0, SIGMA, HIST)))
        offs = []
        for sc in scales:
            h = round(base_half * sc, 2)
            offs.append((-h, h))
        tp = [true_p(*o) for o in offs]
        implied = [p + MARGIN for p in tp]                      # Deriv: fair price plus a small margin
        pm = [1.0 / i for i in implied]

        # ---- OLD pipeline: regime gate -> 20-candle vol -> bootstrap -> max edge
        c300 = closes[-300:]
        rets = log_returns(c300)
        reg = detect_regime(c300)
        if reg.regime.value in ranges and reg.confidence >= 0.55:
            vol20 = realized_volatility(rets[-20:])
            best = None
            for k, (lo, hi) in enumerate(offs):
                mc = estimate_probability_in_range(PRICE, rets, DUR, PRICE + lo, PRICE + hi, vol20, 3000, seed=k)
                d = evaluate(mc.probability, mc.probability_uncertainty, pm[k] * 1.0, 1.0, 1.0, MIN_EDGE, 0.0, 0.06,
                             model_disagreement=mc.model_disagreement, max_model_disagreement=0.05,
                             regime_confidence=reg.confidence, min_regime_confidence=0.0)
                if d.accept and (best is None or d.edge > best[1]):
                    best = (k, d.edge, mc.probability)
            if best:
                k = best[0]
                res["old"].append(dict(claimed=best[1], bias=best[2] - tp[k], true_edge=tp[k] - implied[k],
                                       true_ev=tp[k] * pm[k] - 1))
        else:
            gated += 1

        # ---- NEW pipeline: long-window sigma -> predictive prob + lcb -> max lcb edge
        sig = estimate_sigma(np.diff(np.log(closes)))
        best = None
        for k, (lo, hi) in enumerate(offs):
            pe = prob_inside(sig, lo, hi, PRICE, DUR)
            lcb = pe.lower(CONF_Z)
            n_cov += 1
            cover += int(lcb <= tp[k])
            d = evaluate(lcb, pe.sd, pm[k], 1.0, 1.0, MIN_EDGE, 0.0, 0.06)
            if d.accept and (best is None or d.edge > best[1]):
                best = (k, d.edge, pe.p)
        if best:
            k = best[0]
            res["new"].append(dict(claimed=best[1], bias=best[2] - tp[k], true_edge=tp[k] - implied[k],
                                   true_ev=tp[k] * pm[k] - 1))

    print(f"Simulated {n_signals} signals. True process: constant-sigma Gaussian walk. Deriv charges fair price + {MARGIN*100:.1f} pts.")
    print(f"So the TRUE edge of every contract is about {-MARGIN*100:+.1f} pts: " + ("a correct model should find (almost) nothing to buy.\n" if MARGIN > 0.01 or MARGIN >= 0 else "a correct model SHOULD buy these.\n"))
    print(f"{'':<22}{'trades taken':>13}{'claimed edge':>14}{'TRUE edge':>11}{'TRUE EV/stake':>15}{'prob. bias':>12}")
    for name, key in (("OLD pipeline", "old"), ("NEW robust model", "new")):
        r = res[key]
        if r:
            print(f"{name:<22}{len(r):13d}{np.mean([x['claimed'] for x in r]):+14.3f}{np.mean([x['true_edge'] for x in r]):+11.3f}"
                  f"{np.mean([x['true_ev'] for x in r]):+15.3f}{np.mean([x['bias'] for x in r]):+12.3f}")
        else:
            print(f"{name:<22}{0:13d}{'-':>14}{'-':>11}{'-':>15}{'-':>12}")
    print(f"\n(old pipeline's regime gate skipped {gated} signals)")
    print(f"NEW model: the 95%-style lower bound sat at or below the true probability in {cover / n_cov * 100:.1f}% of {n_cov} pricings (target >= 95%)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "journal" and len(sys.argv) >= 4:
        journal(sys.argv[2], sys.argv[3])
    elif mode == "simulate":
        simulate(int(sys.argv[2]) if len(sys.argv) > 2 else 1200,
                 margin=float(sys.argv[3]) if len(sys.argv) > 3 else 0.006)
    else:
        sys.exit(__doc__)

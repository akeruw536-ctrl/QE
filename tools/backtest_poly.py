"""
Replay the polynomial layer over the trade journal.

    python -I backtest_poly.py trades.csv candles.csv /path/to/qe-repo

For every journal trade that has >= WINDOW completed 1-minute candles before it:
  * rebuild the polynomial exactly as the bot would (app/models/polynomial.py)
  * GATE test: which trades would POLY_MAX_Z have skipped, and did those lose more?
  * DRIFT test: re-price the trade's own barriers with the bot's Monte Carlo with
    and without the polynomial drift (same random numbers), compare Brier score.
"""
import sys

import numpy as np
import pandas as pd

trades_csv, candles_csv, repo = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
from app.features.stats import log_returns, realized_volatility          # noqa: E402
from app.models.monte_carlo import estimate_probability_in_range          # noqa: E402
from app.models.polynomial import fit_polynomial                          # noqa: E402

WINDOW, DEGREE, WEIGHT, MAXSIG, HIST = 30, 2, 0.5, 2.0, 300

tr = pd.read_csv(trades_csv)
cd = pd.read_csv(candles_csv)
series = {s: (g.sort_values("epoch").epoch.to_numpy(), g.sort_values("epoch").close.to_numpy(float))
          for s, g in cd.groupby("symbol")}

rows = []
for r in tr.itertuples():
    if r.symbol not in series:
        continue
    ep, cl = series[r.symbol]
    i = np.searchsorted(ep + 60, r.opened_at, side="right") - 1      # last COMPLETED candle
    if i < WINDOW - 1:
        continue
    if r.opened_at - ep[i] > 180 or ep[i] - ep[i - WINDOW + 1] > (WINDOW - 1) * 60 + 120:
        continue                                                     # candle data missing around this trade
    closes = cl[max(0, i - HIST + 1): i + 1]
    fit = fit_polynomial(closes, DEGREE, WINDOW, int(r.duration_minutes), WEIGHT, MAXSIG)
    if fit is None:
        continue
    win = int(r.result == "WIN")
    rows.append(dict(
        trade_id=r.trade_id, symbol=r.symbol, t=r.opened_at, win=win, pl=r.profit_loss, stake=r.stake,
        unit_pl=(r.payout_multiplier - 1.0) if win else -1.0,
        z=fit.z, absz=abs(fit.z), r2=fit.r2, disp=fit.displacement, slope=fit.slope,
        closes=closes, entry=r.entry_price, lo=r.lower_barrier, hi=r.upper_barrier,
        dur=int(r.duration_minutes), raw_p=r.raw_probability, cal_p=r.calibrated_probability,
    ))
d = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
print(f"Trades with enough candle history: {len(d)} of {len(tr)}  "
      f"(win rate {d.win.mean():.3f}, unit P/L {d.unit_pl.sum():+.1f}, actual P/L {d.pl.sum():+.2f})")
if len(d) < 30:
    sys.exit("Too few covered trades to test anything.")

print("\n=== GATE: what happens to the trades POLY_MAX_Z would have skipped ===")
print(f"{'max_z':>6} {'min_r2':>6} | {'skipped':>7} {'win%':>6} {'unitPL':>8} | {'kept':>5} {'win%':>6} {'unitPL':>8} | skipped-vs-kept win% diff (z-score)")
def line(mz, mr):
    veto = (d.absz > mz) & (d.r2 >= mr)
    a, b = d[veto], d[~veto]
    if len(a) < 5 or len(b) < 5:
        return None
    p = d.win.mean(); se = np.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
    zs = (a.win.mean() - b.win.mean()) / se if se else 0
    print(f"{mz:6.2f} {mr:6.1f} | {len(a):7d} {a.win.mean()*100:6.1f} {a.unit_pl.sum():8.1f} | {len(b):5d} {b.win.mean()*100:6.1f} {b.unit_pl.sum():8.1f} | {(a.win.mean()-b.win.mean())*100:+5.1f} pts ({zs:+.2f})")
for mz in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
    for mr in (0.0, 0.5):
        line(mz, mr)

print("\n=== GATE, honest version: pick threshold on the first 60% in time, test on the last 40% ===")
cut = int(len(d) * 0.6); tr_d, te_d = d.iloc[:cut], d.iloc[cut:]
best = None
for mz in (0.25, 0.5, 0.75, 1.0, 1.5):
    v = tr_d[tr_d.absz > mz]
    if len(v) >= 10:
        gain = -v.unit_pl.sum()          # what skipping them would have saved on the training part
        if best is None or gain > best[1]:
            best = (mz, gain, len(v))
if best:
    mz = best[0]; v = te_d[te_d.absz > mz]; k = te_d[te_d.absz <= mz]
    print(f"best threshold on training part: max_z={mz} (would have saved {best[1]:+.1f} units on {best[2]} skipped trades)")
    print(f"on the untouched last 40% ({len(te_d)} trades): skipped {len(v)} trades with win% {v.win.mean()*100 if len(v) else float('nan'):.1f} "
          f"unit P/L {v.unit_pl.sum():+.1f}; kept {len(k)} trades win% {k.win.mean()*100:.1f} unit P/L {k.unit_pl.sum():+.1f}; "
          f"all trades unit P/L {te_d.unit_pl.sum():+.1f}")

print("\n=== DRIFT: does shifting the Monte Carlo by the polynomial make its probabilities more accurate? ===")
p_off, p_on = [], []
for r in d.itertuples():
    rets = log_returns(r.closes)
    vol = realized_volatility(rets[-20:])
    kw = dict(current_price=r.entry, returns_pool=rets, steps=r.dur, lower_barrier=r.lo, upper_barrier=r.hi,
              current_volatility=vol, n_paths=6000, seed=7)
    p_off.append(estimate_probability_in_range(**kw).probability)
    p_on.append(estimate_probability_in_range(**kw, drift=r.disp).probability)
d["p_off"], d["p_on"] = p_off, p_on
def brier(p): return float(np.mean((np.clip(p, 0, 1) - d.win) ** 2))
def logloss(p): p = np.clip(p, 1e-4, 1 - 1e-4); return float(-np.mean(d.win * np.log(p) + (1 - d.win) * np.log(1 - p)))
print(f"{'model':<28}{'avg prob':>9}{'actual win':>11}{'Brier':>9}{'log-loss':>10}")
print(f"{'always predict base rate':<28}{d.win.mean():9.3f}{d.win.mean():11.3f}{brier(np.full(len(d), d.win.mean())):9.4f}{logloss(np.full(len(d), d.win.mean())):10.4f}")
print(f"{'bot MC (as journaled)':<28}{d.raw_p.mean():9.3f}{d.win.mean():11.3f}{brier(d.raw_p):9.4f}{logloss(d.raw_p):10.4f}")
print(f"{'MC re-run, drift OFF':<28}{d.p_off.mean():9.3f}{d.win.mean():11.3f}{brier(d.p_off):9.4f}{logloss(d.p_off):10.4f}")
print(f"{'MC re-run, drift ON':<28}{d.p_on.mean():9.3f}{d.win.mean():11.3f}{brier(d.p_on):9.4f}{logloss(d.p_on):10.4f}")
better = ((d.p_on - d.win) ** 2 < (d.p_off - d.win) ** 2).mean()
print(f"drift ON closer to the outcome on {better*100:.1f}% of trades (50% = no difference)")
print("(lower Brier / log-loss = more accurate probabilities)")
d.drop(columns=["closes"]).to_csv("backtest_rows.csv", index=False)
print("\nPer-trade results saved to backtest_rows.csv")

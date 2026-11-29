# Quantum Ends (QE)

Python port of the **QUANTUM ENDS-IN-OUT** Deriv Bot, built on ER's
infrastructure (Deriv client, journal, settlement, restart safety, `/stats`).
Deploys exactly like ER: Dockerfile + `python run.py` on Railway.

## What was ported from the XML

| XML | QE |
|---|---|
| 1HZ90V, Ends Between (EXPIRYRANGE), 2 min | `SYMBOLS`, `DURATION_MINUTES` |
| Buy when EMA(7) crosses **below** EMA(14) on the tick stream, last tick is a fall, last 60s candle is black | `app/strategy/signals.py` (tick-driven, fires on the exact tick) |
| Barriers +41.457 / -41.31 | `FIXED_BARRIERS` (rounded to 2dp: Deriv rejects more on some symbols) |
| Martingale: first stake 1, factor 1.5 (stake x2.5), level 5, start after loss 1, reset after level | `STAKING_MODE=xml_martingale`, ladder 1 / 2.5 / 6.25 / 15.62 / 39.06 / 97.65 / back to 1 |
| Target profit 62, stop loss 200 | `TARGET_PROFIT`, `STOP_LOSS` (day P&L from the journal) |
| One contract at a time | `MAX_CONCURRENT_CONTRACTS=1` |

## What was added (each can be switched off)

1. **Regime gate** (`USE_REGIME_GATE`): an Ends Between pays when price stays put, while an EMA cross is a trend-start signal. Trades only in range-like regimes (`RANGE_REGIMES`).
2. **Monte Carlo + calibration + live proposal + edge gate** (`USE_EDGE_GATE`, `MIN_EDGE`, `MIN_EV`): prices the probability of finishing inside the barriers, compares it with what Deriv charges, and learns from settled trades.
3. **Adaptive barriers** (`BARRIER_SCALES`, `BARRIER_SELECTION`): on every signal, 9 widths (0.6x to 2.0x the XML width) are quoted live in parallel; every one that passes the gates is a candidate and the best is bought. `BARRIER_SELECTION=edge` (default) picks the highest edge, `ev` the highest expected profit per stake. `BARRIER_SCALES=1.0` = XML barriers only.
4. **Volatility-scaled barriers** (`BARRIER_MODE=auto|vol|fixed`): the XML's 41 points only make sense for 1HZ90V (it is ~1 sigma of a 2-minute move there). Other symbols get `BARRIER_VOL_MULTIPLE x sigma x sqrt(minutes)`.
5. **Trading hours** (`TRADING_WINDOWS_UTC`): per-symbol windows in UTC/GMT, e.g. `1HZ10V:0-9,RDBEAR:9-24`. Start is inclusive, end is exclusive (`0-9` = 00:00-08:59, `9-24` = 09:00-23:59); `22-4` wraps midnight; repeat a symbol for several windows (`RDBEAR:0-2,RDBEAR:9-24`). Symbols not listed trade all day; unset/empty = no restriction. Signals outside a symbol's window are ignored before any proposal or Monte Carlo work. A typo is reported at startup (and LIVE mode falls back to shadow-only, like any other config problem). `/stats` shows `trading_windows_utc` and `in_window_now`.
6. **Safety rails**: `STAKING_MAXIMUM_STAKE` (the XML had none), session halt that lasts until 00:00 UTC instead of stopping forever, DB retry/fallback, restart-safe ladder.

7. **Polynomial layer** (`USE_POLY_GATE`, `USE_POLY_DRIFT`, both off by default; `app/models/polynomial.py`): a least-squares polynomial `p(t) = c0 + c1 t + c2 t^2 (+ c3 t^3)` is fitted to the last `POLY_WINDOW` candle closes (`POLY_DEGREE` 1-3). Its derivative gives the live slope and curvature; solving `p'(t) = 0` gives the turning point; `p(H) - p(0)` (H = contract minutes) is the projected move.
   - **Gate** (`POLY_MAX_Z`, `POLY_MIN_R2`): skip the signal when the curve projects a move bigger than `POLY_MAX_Z` random-walk sigmas and explains at least `POLY_MIN_R2` of the window (a trending market is a poor fit for Ends Between). Rejection reason `POLY TREND z=... r2=...`.
   - **Drift** (`POLY_DRIFT_WEIGHT`, `POLY_MAX_DRIFT_SIGMAS`): shift the Monte Carlo finishing prices by the projected move, shrunk by the weight and clamped, so an asymmetric barrier pair is priced against where the curve says price is heading. Polynomials extrapolate badly, which is why both guards exist.
   - Defaults are untuned starting points. Judge them in shadow mode the same way as the other layers.

8. **Robust probability model** (`PROBABILITY_MODEL=robust`, the default; `app/models/robust_probability.py`). Replaces the old 20-candle-volatility bootstrap, which a journal analysis showed was over-confident (it claimed 56.6 % average win probability, 79 % on wide barriers; actual 51.6 %, 54 %). What it does differently:
   - **One long-window, outlier-trimmed volatility** (`CANDLE_HISTORY_COUNT`, default 2000 candles; `SIGMA_TRIM`) instead of the noisy last-20-candles number. The synthetic indices have a constant sigma, so the old "volatility regime" was sampling noise, and trading on a LOW reading guaranteed under-estimating risk.
   - **Honest uncertainty**: the probability is integrated over the volatility's own uncertainty (`SIGMA_MODEL_RISK` is a floor), giving a probability and a standard deviation.
   - **Conservative edge test**: the edge gate uses `p - CONFIDENCE_Z * sd` (default 1.645), so a fluke high estimate or the best-of-9-widths pick cannot create an "edge" by itself.
   - **Scheduled-jump block** (`JUMP_TIMES_UTC`, default `RDBEAR:00:00,RDBULL:00:00`): those indices jump 3-18 % at 00:00 UTC every day. A contract whose life includes it is never traded; the jump candle is also excluded from the volatility estimate and the bootstrap pool.
   - The old bootstrap still runs as a cross-check (feeds `model_disagreement`) but now uses the long-window sigma and a jump-free pool.
   - Calibration buckets are not applied to the new model (`CALIBRATE_ROBUST=false`): they were learned on the old model's outputs. New rows are tagged `model_version=qe-v2-robust`.
   - Validate it yourself: `python tools/validate_model.py simulate` (known-truth market) and `python tools/validate_model.py journal trades.csv candles.csv`. `tools/fetch_candles.py` downloads the candle history.

9. **Win-rate and blow-up controls** (all env-var driven):
   - `BARRIER_MODE=target` + `TARGET_WIN_PROBS=0.85,0.90,0.95` + `BARRIER_SELECTION=winprob`: barriers are SIZED from the robust model so the conservative win probability hits each target, then the highest-probability acceptable quote is bought. On the real candle history, barriers sized for 70/80/85/90/95 % finished inside 72/82/87/92/96 % of the time (never below target).
   - `DECISION_MODE=active` (default) trades the best-EV candidate if its cost is within `MAX_COST`; `strict` demands a positive lower-bound edge.
   - `SIGNAL_MODE=ema|quote|both`: `quote` scans every `QUOTE_SCAN_SECONDS` instead of waiting for an EMA cross. No entry-timing signal was found in the data (no volatility clustering, no hour-of-day effect, no effect after the cross), so the win rate is set by the barrier width, not by when you enter.
   - `STAKING_MODE=fractional` + `STAKE_FRACTION=0.01`: stake = 1 % of the live balance; a losing streak SHRINKS the stake. `MAX_LOSS_STREAK=2` + `STREAK_PAUSE_MINUTES=30`: cool off after straight losses.
   - `USE_BREAK_GUARD=true`: stops trading when the last `BREAK_WINDOW` candles are statistically inconsistent with the long-run volatility, or contain a move beyond `BREAK_MAX_SIGMAS` (scheduled midnight jumps are ignored by it, and blocked separately by `JUMP_TIMES_UTC`).
   - `python tools/risk_sim.py 27 1000` shows the chance of blowing the account for each staking rule and win rate.

   Suggested Railway variables for a cautious start: `PROBABILITY_MODEL=robust BARRIER_MODE=target TARGET_WIN_PROBS=0.85,0.90,0.95 BARRIER_SELECTION=winprob DECISION_MODE=active MAX_COST=0.10 STAKING_MODE=fractional STAKE_FRACTION=0.01 MAX_LOSS_STREAK=2 SIGNAL_MODE=quote SHADOW_MODE=true DERIV_ACCOUNT_MODE=DEMO`

With `USE_REGIME_GATE=false USE_EDGE_GATE=false BARRIER_SCALES=1.0 STAKING_MAXIMUM_STAKE=100` it is the plain XML strategy.

## Railway
Variables: see `.env.example`. Start with `DERIV_ACCOUNT_MODE=DEMO`, `SHADOW_MODE=true`, `DB_SCHEMA=qe`.
Logs to look for: `STAKE LADDER`, `tick stream subscribed`, `SIGNAL DOWN`, `TRADE EXECUTED` / `SHADOW TRADE`, `SETTLED`.
`/stats` shows session P&L, loss streak, next stake, win rate vs predicted probability.

## Known limits
- The XML's "candle index 1" is implemented as the last **completed** 60s candle (`CANDLE_REFERENCE=forming` for the live one). Check this against how your XML behaved.
- Tick streaming is new to this client (ER polls). It routes by subscription id with a symbol fallback, but verify `SIGNAL` lines appear on demo.
- An EMA cross has no demonstrated relationship with whether price stays in range. Judge it by `/stats` (win rate vs `avg_implied`) over a few hundred shadow trades.

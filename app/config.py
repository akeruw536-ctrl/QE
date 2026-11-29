"""
Central configuration. Everything secret or environment-specific comes from
env vars so the same image runs unmodified on Railway.

Defaults reproduce the original Deriv Bot (Blockly) strategy exactly where
the XML specified a value; every deviation or addition is marked
"[XML]" (taken from the XML) or "[ADDED]" (an intelligence layer / safety
rail that the XML did not have) so it is obvious what you are changing.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from app.strategy.risk import parse_trading_windows


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name: str, default: List[str]) -> List[str]:
    val = os.getenv(name)
    if not val:
        return default
    return [s.strip() for s in val.split(",") if s.strip()]


def _env_float_list(name: str, default: List[float]) -> List[float]:
    val = os.getenv(name)
    if not val:
        return default
    return [float(s) for s in val.split(",") if s.strip()]


def parse_fixed_barriers(raw: str) -> Dict[str, Tuple[float, float]]:
    """'1HZ90V:41.457:41.31,R_100:1.2:1.2' -> {'1HZ90V': (41.457, 41.31), ...}
    Each entry is SYMBOL:UPPER_OFFSET:LOWER_OFFSET, both positive point
    distances from the entry spot (the XML used +41.457 / -41.31)."""
    out: Dict[str, Tuple[float, float]] = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        sym, up, lo = part.split(":")
        out[sym.strip()] = (abs(float(up)), abs(float(lo)))
    return out


@dataclass
class StakingConfig:
    # "xml_martingale" (the XML's ladder) or "fixed"
    mode: str = field(default_factory=lambda: os.getenv("STAKING_MODE", "xml_martingale"))
    # [XML] First Stake = 1
    first_stake: float = float(os.getenv("FIRST_STAKE", "1.0"))
    minimum_stake: float = float(os.getenv("STAKING_MINIMUM_STAKE", "0.35"))
    # [ADDED] hard ceiling applied AFTER the ladder. The XML had none: with
    # first stake 1 / factor 1.5 / level 5 its top rung is 97.66. Set this to
    # 100 to reproduce the XML exactly.
    maximum_stake: float = float(os.getenv("STAKING_MAXIMUM_STAKE", "25.0"))
    # [XML] Martingale Factor = 1.5: each loss does Stake += Stake * factor,
    # i.e. the stake is multiplied by (1 + factor) = 2.5.
    martingale_factor: float = float(os.getenv("MARTINGALE_FACTOR", "1.5"))
    # [XML] Martingale Level = 5: escalate through the first 5 losses, then
    # drop back to the first stake until a win resets the streak.
    martingale_level: int = int(os.getenv("MARTINGALE_LEVEL", "5"))
    # [XML] Do Martingale After = 1: start escalating from the 1st loss.
    martingale_start: int = int(os.getenv("MARTINGALE_START", "1"))
    # [ADDED] STAKING_MODE=fractional: stake = STAKE_FRACTION x current balance (floor: minimum
    # stake, ceiling: maximum stake). No martingale: a losing streak SHRINKS the stake instead
    # of growing it. ASSUMED_BALANCE is used only when the balance cannot be read (shadow/demo).
    fraction: float = float(os.getenv("STAKE_FRACTION", "0.01"))
    assumed_balance: float = float(os.getenv("ASSUMED_BALANCE", "30"))


@dataclass
class MonteCarloConfig:
    minimum_paths: int = 10_000
    default_paths: int = int(os.getenv("MC_PATHS", "25000"))
    maximum_paths: int = 100_000
    near_threshold_band: float = 0.03


@dataclass
class Config:
    # --- Deriv connection ---
    deriv_api_token: str = field(default_factory=lambda: os.getenv("DERIV_API_TOKEN", ""))
    deriv_app_id: str = field(default_factory=lambda: os.getenv("DERIV_APP_ID", "1089"))
    deriv_endpoint: str = field(
        default_factory=lambda: os.getenv("DERIV_WS_URL", "wss://ws.derivws.com/websockets/v3")
    )
    # DEMO is the only default that is safe; LIVE must be requested explicitly.
    account_mode: str = field(default_factory=lambda: os.getenv("DERIV_ACCOUNT_MODE", "DEMO").upper())

    # --- persistence ---
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    sqlite_path: str = field(default_factory=lambda: os.getenv("SQLITE_PATH", "data/quantumends.db"))
    # [ADDED] own Postgres schema by default so QE never collides with ER's
    # tables when both share one Supabase project. DB_SCHEMA= (empty) -> public.
    db_schema: str = field(default_factory=lambda: os.getenv("DB_SCHEMA", "qe").strip())

    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # --- market / contract ---
    # [XML] 1HZ90V, EXPIRYRANGE ("Ends Between"), 2 minute duration
    symbols: List[str] = field(default_factory=lambda: _env_list("SYMBOLS", ["1HZ90V"]))
    duration_minutes: int = int(os.getenv("DURATION_MINUTES", "2"))

    # --- entry signal ---
    # [XML] EMA(7) vs EMA(14) over the tick stream
    ema_fast: int = int(os.getenv("EMA_FAST", "7"))
    ema_slow: int = int(os.getenv("EMA_SLOW", "14"))
    # [XML] only the bearish cross ("Crossing DOWN"). "down", "up" or "both".
    signal_directions: str = field(default_factory=lambda: os.getenv("SIGNAL_DIRECTIONS", "down").lower())
    # [XML] last tick must be a fall (check_direction == fall) / candle black
    require_tick_confirmation: bool = field(default_factory=lambda: _env_bool("REQUIRE_TICK_CONFIRMATION", True))
    require_candle_confirmation: bool = field(default_factory=lambda: _env_bool("REQUIRE_CANDLE_CONFIRMATION", True))
    # [XML] 60s candles. "closed" = most recent COMPLETED candle (default),
    # "forming" = the candle still being built.
    candle_granularity_seconds: int = int(os.getenv("CANDLE_GRANULARITY_SECONDS", "60"))
    candle_reference: str = field(default_factory=lambda: os.getenv("CANDLE_REFERENCE", "closed").lower())
    tick_buffer: int = int(os.getenv("TICK_BUFFER", "600"))

    # --- barriers ---
    # "fixed": XML points offsets, "vol": volatility-scaled, "auto": fixed for
    # symbols listed in FIXED_BARRIERS, vol-scaled for everything else.
    barrier_mode: str = field(default_factory=lambda: os.getenv("BARRIER_MODE", "auto").lower())
    # [XML] +41.457 / -41.31 on 1HZ90V
    fixed_barriers: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: parse_fixed_barriers(os.getenv("FIXED_BARRIERS", "1HZ90V:41.457:41.31"))
    )
    # vol mode half-width = multiple * 1-minute sigma * sqrt(duration) * price.
    # At 1HZ90V's usual sigma, 1.0 reproduces the XML's ~41 points.
    barrier_vol_multiple: float = float(os.getenv("BARRIER_VOL_MULTIPLE", "1.0"))
    # [ADDED] intelligence layer: also price barrier widths scaled around the
    # base (XML) width and take the best live-priced EV. "1.0" = XML only.
    # Widths are multiples of the base (XML / vol) width, so the search is
    # adaptive: every signal prices all of them live and keeps the best.
    barrier_scales: List[float] = field(
        default_factory=lambda: _env_float_list("BARRIER_SCALES", [0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0])
    )
    # What "best" means among the ACCEPTED candidates: "edge" (model probability
    # minus Deriv's implied probability) or "ev" (edge x payout, i.e. expected
    # profit per stake). They can disagree: a tight barrier has a big payout
    # and a small edge, a wide one the reverse.
    barrier_selection: str = field(default_factory=lambda: os.getenv("BARRIER_SELECTION", "edge").lower())

    # --- intelligence gates ([ADDED], each can be switched off) ---
    use_regime_gate: bool = field(default_factory=lambda: _env_bool("USE_REGIME_GATE", True))
    range_regimes: List[str] = field(
        default_factory=lambda: _env_list(
            "RANGE_REGIMES",
            ["LOW_VOLATILITY_RANGE", "NORMAL_RANGE", "VOLATILITY_CONTRACTION", "MEAN_REVERTING"],
        )
    )
    min_regime_confidence: float = float(os.getenv("MIN_REGIME_CONFIDENCE", "0.55"))

    use_edge_gate: bool = field(default_factory=lambda: _env_bool("USE_EDGE_GATE", True))
    min_payout_multiplier: float = float(os.getenv("MIN_PAYOUT_MULTIPLIER", "1.0"))
    min_edge: float = float(os.getenv("MIN_EDGE", "0.02"))
    min_ev: float = float(os.getenv("MIN_EV", "0.0"))
    max_probability_uncertainty: float = float(os.getenv("MAX_PROB_UNCERTAINTY", "0.06"))
    max_model_disagreement: float = float(os.getenv("MAX_MODEL_DISAGREEMENT", "0.05"))

    # --- polynomial layer ([ADDED], both OFF by default) ---
    # Least-squares polynomial fitted to the last POLY_WINDOW candle closes
    # (see app/models/polynomial.py). POLY_DEGREE is 1..3.
    poly_degree: int = int(os.getenv("POLY_DEGREE", "2"))
    poly_window: int = int(os.getenv("POLY_WINDOW", "30"))
    # Gate: skip the signal when the fitted curve projects a move over the
    # contract life larger than POLY_MAX_Z random-walk sigmas (a trending
    # market is a poor fit for Ends Between), provided the fit explains at
    # least POLY_MIN_R2 of the window.
    use_poly_gate: bool = field(default_factory=lambda: _env_bool("USE_POLY_GATE", False))
    poly_max_z: float = float(os.getenv("POLY_MAX_Z", "1.0"))
    poly_min_r2: float = float(os.getenv("POLY_MIN_R2", "0.5"))
    # Drift: shift the Monte Carlo finishing prices by the fitted displacement,
    # shrunk by POLY_DRIFT_WEIGHT (0..1) and clamped to POLY_MAX_DRIFT_SIGMAS.
    use_poly_drift: bool = field(default_factory=lambda: _env_bool("USE_POLY_DRIFT", False))
    poly_drift_weight: float = float(os.getenv("POLY_DRIFT_WEIGHT", "0.5"))
    poly_max_drift_sigmas: float = float(os.getenv("POLY_MAX_DRIFT_SIGMAS", "2.0"))

    # --- probability model ([ADDED]) ---
    # "robust" (default): long-window trimmed volatility + parameter uncertainty +
    # lower-confidence-bound edge test + scheduled-jump block (app/models/
    # robust_probability.py). "bootstrap": the original 20-candle-volatility
    # Monte Carlo, kept for comparison only (it was shown to be over-confident).
    probability_model: str = field(default_factory=lambda: os.getenv("PROBABILITY_MODEL", "robust").lower())
    # An edge must survive CONFIDENCE_Z standard deviations of the model's own
    # uncertainty: the test uses p - z*sd instead of p.
    confidence_z: float = float(os.getenv("CONFIDENCE_Z", "1.645"))
    # Returns beyond this many robust sigmas are dropped from the volatility
    # estimate (removes scheduled jumps); SIGMA_MODEL_RISK is a floor on the
    # relative uncertainty of sigma ("the process may not be exactly Gaussian").
    sigma_trim: float = float(os.getenv("SIGMA_TRIM", "5.0"))
    sigma_model_risk: float = float(os.getenv("SIGMA_MODEL_RISK", "0.02"))
    min_sigma_candles: int = int(os.getenv("MIN_SIGMA_CANDLES", "120"))
    # Known once-a-day jumps (RDBEAR/RDBULL re-anchor at 00:00 UTC, 3-18 %).
    # A contract whose life includes one is never traded. SYMBOL:HH:MM, UTC.
    jump_times_raw: str = field(default_factory=lambda: os.getenv("JUMP_TIMES_UTC", "RDBEAR:00:00,RDBULL:00:00").strip())
    # Apply the old bucket calibrator to the robust model too. OFF by default:
    # its buckets were learned on the OLD model's outputs.
    calibrate_robust: bool = field(default_factory=lambda: _env_bool("CALIBRATE_ROBUST", False))

    # --- decision + trigger ([ADDED]) ---
    # DECISION_MODE "active" (default): Deriv's margin makes almost every contract slightly
    # negative-EV, so waiting for a positive edge means never trading. Active mode trades the
    # CHEAPEST contract at each opportunity: it takes the candidate with the best estimated EV
    # as long as its estimated cost (1 - p*payout_multiplier) is at most MAX_COST of the stake.
    # "strict": trade only when the lower-confidence-bound edge clears MIN_EDGE (rarely, if ever).
    decision_mode: str = field(default_factory=lambda: os.getenv("DECISION_MODE", "active").lower())
    max_cost: float = float(os.getenv("MAX_COST", "0.04"))
    # SIGNAL_MODE "ema": the original EMA-cross trigger. "quote": scan what Deriv charges every
    # QUOTE_SCAN_SECONDS and take the cheapest acceptable contract (no EMA). "both": either.
    signal_mode: str = field(default_factory=lambda: os.getenv("SIGNAL_MODE", "ema").lower())
    quote_scan_seconds: float = float(os.getenv("QUOTE_SCAN_SECONDS", "60"))

    # --- target-probability barriers + risk guards ([ADDED]) ---
    # BARRIER_MODE=target sizes the barriers from the robust model so that the (conservative)
    # win probability hits each value in TARGET_WIN_PROBS; the bot then trades the best one.
    # Pair with BARRIER_SELECTION=winprob to take the highest-probability acceptable quote.
    target_win_probs: List[float] = field(
        default_factory=lambda: _env_float_list("TARGET_WIN_PROBS", [0.80, 0.85, 0.90]))
    # Volatility-break guard: if the last BREAK_WINDOW candles are statistically inconsistent
    # with the long-run sigma (chi-square p < BREAK_P) or contain a move beyond
    # BREAK_MAX_SIGMAS, the process may have changed and nothing is traded until it settles.
    use_break_guard: bool = field(default_factory=lambda: _env_bool("USE_BREAK_GUARD", True))
    break_window: int = int(os.getenv("BREAK_WINDOW", "30"))
    break_p: float = float(os.getenv("BREAK_P", "0.0001"))
    break_max_sigmas: float = float(os.getenv("BREAK_MAX_SIGMAS", "7"))
    # After MAX_LOSS_STREAK losses in a row, wait STREAK_PAUSE_MINUTES before trading again
    # (and again after each further loss). 0 = off.
    max_loss_streak: int = int(os.getenv("MAX_LOSS_STREAK", "0"))
    streak_pause_minutes: float = float(os.getenv("STREAK_PAUSE_MINUTES", "30"))

    # --- trading hours ([ADDED]) ---
    # Per-symbol UTC (GMT) trading windows, e.g. "1HZ10V:0-9,RDBEAR:9-24".
    # Start inclusive, end exclusive, wraps midnight if start > end. Symbols
    # not listed trade all day; empty/unset = no restriction at all.
    trading_windows_raw: str = field(default_factory=lambda: os.getenv("TRADING_WINDOWS_UTC", "").strip())

    # --- session limits ---
    # [XML] Target Profit = 62, Stop Loss = 200. 0 disables either one.
    target_profit: float = float(os.getenv("TARGET_PROFIT", "62"))
    stop_loss: float = float(os.getenv("STOP_LOSS", "200"))
    # [ADDED] The XML simply stopped. A Railway service must not idle forever,
    # so by default the halt lasts until 00:00 UTC and trading resumes with a
    # fresh session. Set SESSION_HALT=false to ignore target/stop entirely.
    session_halt: bool = field(default_factory=lambda: _env_bool("SESSION_HALT", True))

    # --- risk ---
    # [XML] one contract at a time (trade_again only after the result)
    max_concurrent_contracts: int = int(os.getenv("MAX_CONCURRENT_CONTRACTS", "1"))
    max_concurrent_per_symbol: int = 1
    # 0 = disabled. Stake committed per UTC day.
    max_daily_exposure: float = float(os.getenv("MAX_DAILY_EXPOSURE", "0"))
    caution_cooldown_seconds: int = int(os.getenv("CAUTION_COOLDOWN_SECONDS", "120"))

    # --- runtime ---
    shadow_mode: bool = field(default_factory=lambda: _env_bool("SHADOW_MODE", True))
    # housekeeping cadence only -- signals are tick-driven, not polled
    scan_interval_seconds: float = float(os.getenv("SCAN_INTERVAL_SECONDS", "10"))
    health_port: int = int(os.getenv("PORT", "8080"))

    staking: StakingConfig = field(default_factory=StakingConfig)
    monte_carlo: MonteCarloConfig = field(default_factory=MonteCarloConfig)

    @property
    def trading_windows(self) -> Dict[str, List[Tuple[int, int]]]:
        """Parsed TRADING_WINDOWS_UTC. A malformed value is reported by
        validate() and treated as 'no windows' here so the bot never crashes
        in a restart loop on a typo (LIVE mode then falls back to shadow)."""
        try:
            return parse_trading_windows(self.trading_windows_raw)
        except ValueError:
            return {}

    def is_live(self) -> bool:
        return self.account_mode == "LIVE"

    def validate(self) -> List[str]:
        problems = []
        if self.is_live() and not self.deriv_api_token:
            problems.append("LIVE mode requested but DERIV_API_TOKEN is not set.")
        if self.staking.mode not in ("xml_martingale", "fixed", "fractional"):
            problems.append("STAKING_MODE must be 'xml_martingale', 'fixed' or 'fractional'.")
        if not 0 < self.staking.fraction <= 0.25:
            problems.append("STAKE_FRACTION must be between 0 and 0.25.")
        if self.staking.first_stake < self.staking.minimum_stake:
            problems.append("FIRST_STAKE below STAKING_MINIMUM_STAKE.")
        if self.staking.maximum_stake < self.staking.first_stake:
            problems.append("STAKING_MAXIMUM_STAKE below FIRST_STAKE.")
        if self.staking.martingale_factor < 0:
            problems.append("MARTINGALE_FACTOR must be >= 0.")
        if self.min_payout_multiplier < 1.0:
            problems.append("MIN_PAYOUT_MULTIPLIER must be >= 1.0.")
        if self.ema_fast >= self.ema_slow:
            problems.append("EMA_FAST must be smaller than EMA_SLOW.")
        if self.signal_directions not in ("down", "up", "both"):
            problems.append("SIGNAL_DIRECTIONS must be down, up or both.")
        if self.candle_reference not in ("closed", "forming"):
            problems.append("CANDLE_REFERENCE must be closed or forming.")
        if self.barrier_mode not in ("auto", "fixed", "vol", "target"):
            problems.append("BARRIER_MODE must be auto, fixed, vol or target.")
        if self.barrier_selection not in ("edge", "ev", "winprob"):
            problems.append("BARRIER_SELECTION must be edge, ev or winprob.")
        if not self.target_win_probs or any(not 0.5 <= t < 1.0 for t in self.target_win_probs):
            problems.append("TARGET_WIN_PROBS must be probabilities between 0.5 and 1.")
        if self.break_window < 10 or not 0 < self.break_p < 0.5 or self.break_max_sigmas <= 3:
            problems.append("BREAK_WINDOW >= 10, 0 < BREAK_P < 0.5 and BREAK_MAX_SIGMAS > 3 are required.")
        if self.max_loss_streak < 0 or self.streak_pause_minutes < 0:
            problems.append("MAX_LOSS_STREAK and STREAK_PAUSE_MINUTES must be >= 0.")
        if not self.barrier_scales or any(s <= 0 for s in self.barrier_scales):
            problems.append("BARRIER_SCALES must be positive numbers.")
        if self.duration_minutes < 1:
            problems.append("DURATION_MINUTES must be >= 1.")
        if self.decision_mode not in ("active", "strict"):
            problems.append("DECISION_MODE must be active or strict.")
        if self.signal_mode not in ("ema", "quote", "both"):
            problems.append("SIGNAL_MODE must be ema, quote or both.")
        if self.max_cost < 0 or self.quote_scan_seconds < 5:
            problems.append("MAX_COST must be >= 0 and QUOTE_SCAN_SECONDS >= 5.")
        if self.probability_model not in ("robust", "bootstrap"):
            problems.append("PROBABILITY_MODEL must be robust or bootstrap.")
        if self.confidence_z < 0 or self.sigma_trim <= 1 or self.sigma_model_risk < 0:
            problems.append("CONFIDENCE_Z/SIGMA_MODEL_RISK must be >= 0 and SIGMA_TRIM > 1.")
        try:
            from app.models.robust_probability import parse_jump_times
            parse_jump_times(self.jump_times_raw)
        except ValueError as exc:
            problems.append(f"JUMP_TIMES_UTC invalid: {exc}")
        if not 1 <= self.poly_degree <= 3:
            problems.append("POLY_DEGREE must be 1, 2 or 3.")
        if self.poly_window < self.poly_degree + 3:
            problems.append("POLY_WINDOW must be at least POLY_DEGREE + 3.")
        if not 0.0 <= self.poly_drift_weight <= 1.0:
            problems.append("POLY_DRIFT_WEIGHT must be between 0 and 1.")
        if self.poly_max_z <= 0 or self.poly_max_drift_sigmas <= 0:
            problems.append("POLY_MAX_Z and POLY_MAX_DRIFT_SIGMAS must be positive.")
        try:
            windows = parse_trading_windows(self.trading_windows_raw)
        except ValueError as exc:
            problems.append(f"TRADING_WINDOWS_UTC invalid: {exc}")
        else:
            unknown = sorted(set(windows) - set(self.symbols))
            if unknown:
                problems.append(f"TRADING_WINDOWS_UTC lists symbols not in SYMBOLS: {', '.join(unknown)}.")
        if self.db_schema and not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", self.db_schema):
            problems.append("DB_SCHEMA must be lowercase letters, digits and _ (e.g. qe).")
        return problems


def load_config() -> Config:
    return Config()

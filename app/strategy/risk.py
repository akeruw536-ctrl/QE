"""
Pure risk-limit helpers (no I/O) so they can be unit tested in isolation.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone


def utc_day_start(now: float | None = None) -> float:
    """Epoch seconds of the most recent 00:00 UTC."""
    dt = datetime.fromtimestamp(time.time() if now is None else now, tz=timezone.utc)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def exposure_allows(staked_today: float, next_stake: float, max_daily_exposure: float) -> bool:
    """True if placing `next_stake` keeps total stake for the UTC day within
    the cap. A cap of 0 or less disables the check."""
    if max_daily_exposure <= 0:
        return True
    return staked_today + next_stake <= max_daily_exposure + 1e-9


def session_status(pnl: float, target_profit: float, stop_loss: float) -> str:
    """The XML's end-of-trade check: 'TARGET' once profit >= Target Profit,
    'STOP' once profit <= -|Stop Loss|, else 'OK'. A limit of 0 (or less)
    disables that side."""
    if target_profit > 0 and pnl >= target_profit:
        return "TARGET"
    if stop_loss > 0 and pnl <= -abs(stop_loss):
        return "STOP"
    return "OK"


def parse_trading_windows(raw: str) -> dict:
    """'1HZ10V:0-9,RDBEAR:9-24' -> {'1HZ10V': [(0, 9)], 'RDBEAR': [(9, 24)]}

    Hours are UTC (GMT), start inclusive, end exclusive, so 0-9 is
    00:00-08:59 and 9-24 is 09:00-23:59. A window with start > end wraps
    midnight (22-4 = 22:00-03:59). Repeat a symbol for several windows
    ('RDBEAR:0-2,RDBEAR:9-24'). A symbol that is not listed is unrestricted.
    Raises ValueError on anything malformed so a typo is caught at startup
    instead of silently trading outside the intended hours."""
    out: dict = {}
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            sym, span = part.split(":")
            start_s, end_s = span.split("-")
            start, end = int(start_s), int(end_s)
        except ValueError:
            raise ValueError(f"bad window {part!r}; expected SYMBOL:START-END, e.g. RDBEAR:9-24") from None
        sym = sym.strip()
        if not sym:
            raise ValueError(f"bad window {part!r}: missing symbol")
        if not (0 <= start <= 24 and 0 <= end <= 24):
            raise ValueError(f"bad window {part!r}: hours must be between 0 and 24")
        if start == end:
            raise ValueError(f"bad window {part!r}: start and end are equal (use 0-24 for all day)")
        out.setdefault(sym, []).append((start, end))
    return out


def window_allows(windows: dict, symbol: str, now: float | None = None) -> bool:
    """True if `symbol` may trade at `now` (epoch seconds, default: now)
    under `windows` from parse_trading_windows. Unlisted symbols and an
    empty config always allow."""
    spans = windows.get(symbol)
    if not spans:
        return True
    hour = datetime.fromtimestamp(time.time() if now is None else now, tz=timezone.utc).hour
    for start, end in spans:
        if start < end:
            if start <= hour < end:
                return True
        elif hour >= start or hour < end:  # wraps midnight
            return True
    return False

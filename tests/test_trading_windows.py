"""TRADING_WINDOWS_UTC: per-symbol trading hours (GMT/UTC)."""
import asyncio
import os
import tempfile
from datetime import datetime, timezone

import pytest

from app.config import Config
from app.strategy.risk import parse_trading_windows, window_allows


def at(hour, minute=0, second=0):
    """Epoch seconds for a fixed UTC date at the given time."""
    return datetime(2026, 11, 20, hour, minute, second, tzinfo=timezone.utc).timestamp()


RULE = parse_trading_windows("1HZ10V:0-9,RDBEAR:9-24")


def test_parse_the_recommended_rule():
    assert RULE == {"1HZ10V": [(0, 9)], "RDBEAR": [(9, 24)]}


def test_empty_or_unset_means_no_restriction():
    assert parse_trading_windows("") == {}
    assert parse_trading_windows("  ") == {}
    assert window_allows({}, "1HZ10V", at(3)) is True


def test_1hz10v_trades_before_nine_only():
    assert window_allows(RULE, "1HZ10V", at(0, 0, 0)) is True
    assert window_allows(RULE, "1HZ10V", at(8, 59, 59)) is True
    assert window_allows(RULE, "1HZ10V", at(9, 0, 0)) is False
    assert window_allows(RULE, "1HZ10V", at(23, 59, 59)) is False


def test_rdbear_trades_from_nine_only():
    assert window_allows(RULE, "RDBEAR", at(0, 0, 0)) is False
    assert window_allows(RULE, "RDBEAR", at(8, 59, 59)) is False
    assert window_allows(RULE, "RDBEAR", at(9, 0, 0)) is True
    assert window_allows(RULE, "RDBEAR", at(23, 59, 59)) is True


def test_unlisted_symbol_is_unrestricted():
    for h in (0, 8, 9, 23):
        assert window_allows(RULE, "R_100", at(h)) is True


def test_window_wrapping_midnight():
    w = parse_trading_windows("RDBEAR:22-4")
    assert window_allows(w, "RDBEAR", at(22)) is True
    assert window_allows(w, "RDBEAR", at(23, 59)) is True
    assert window_allows(w, "RDBEAR", at(0)) is True
    assert window_allows(w, "RDBEAR", at(3, 59)) is True
    assert window_allows(w, "RDBEAR", at(4)) is False
    assert window_allows(w, "RDBEAR", at(21, 59)) is False


def test_multiple_windows_for_one_symbol():
    w = parse_trading_windows("RDBEAR:0-2, RDBEAR:9-24")
    assert [window_allows(w, "RDBEAR", at(h)) for h in (0, 1, 2, 8, 9, 23)] == [True, True, False, False, True, True]


def test_whole_day_window():
    w = parse_trading_windows("RDBEAR:0-24")
    assert all(window_allows(w, "RDBEAR", at(h)) for h in range(24))


@pytest.mark.parametrize("bad", [
    "RDBEAR", "RDBEAR:9", "RDBEAR:9-", "RDBEAR:a-b", "RDBEAR:9-25", "RDBEAR:-1-5",
    "RDBEAR:9-9", ":9-24", "RDBEAR:9-12-15",
])
def test_malformed_values_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_trading_windows(bad)


def test_config_reads_the_env_var(monkeypatch):
    monkeypatch.setenv("SYMBOLS", "1HZ10V,RDBEAR")
    monkeypatch.setenv("TRADING_WINDOWS_UTC", "1HZ10V:0-9,RDBEAR:9-24")
    cfg = Config()
    assert cfg.trading_windows == {"1HZ10V": [(0, 9)], "RDBEAR": [(9, 24)]}
    assert not [p for p in cfg.validate() if "TRADING_WINDOWS" in p]


def test_config_unset_is_no_restriction(monkeypatch):
    monkeypatch.delenv("TRADING_WINDOWS_UTC", raising=False)
    cfg = Config()
    assert cfg.trading_windows == {}
    assert not [p for p in cfg.validate() if "TRADING_WINDOWS" in p]


def test_config_flags_a_typo_without_crashing(monkeypatch):
    monkeypatch.setenv("TRADING_WINDOWS_UTC", "RDBEAR:9to24")
    cfg = Config()
    assert cfg.trading_windows == {}                                   # no crash loop
    assert any("TRADING_WINDOWS_UTC invalid" in p for p in cfg.validate())  # but it is reported


def test_config_flags_a_symbol_that_is_not_traded(monkeypatch):
    monkeypatch.setenv("SYMBOLS", "1HZ10V,RDBEAR")
    monkeypatch.setenv("TRADING_WINDOWS_UTC", "RDBULL:9-24")
    assert any("RDBULL" in p for p in Config().validate())


@pytest.fixture
def bot(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    monkeypatch.setenv("SQLITE_PATH", path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SYMBOLS", "1HZ10V,RDBEAR")
    monkeypatch.setenv("TRADING_WINDOWS_UTC", "1HZ10V:0-9,RDBEAR:9-24")
    import run
    b = run.Bot()
    b.storage.init_schema()
    return b


def _signal_at(bot, monkeypatch, symbol, hour):
    """Drive the real _process_signal at a fixed UTC hour and report whether
    it got past the window gate (it will then touch the detector)."""
    import app.strategy.risk as risk
    real_time = risk.time.time
    monkeypatch.setattr(risk.time, "time", lambda: at(hour, 30))
    reached = []

    class Probe:
        def __getitem__(self, key):
            reached.append(key)
            raise RuntimeError("past the window gate")

    bot.detectors = Probe()
    try:
        asyncio.run(bot._process_signal(symbol, "down"))
    except RuntimeError:
        pass
    finally:
        monkeypatch.setattr(risk.time, "time", real_time)
    return bool(reached)


def test_bot_ignores_signals_outside_the_window_and_passes_inside(bot, monkeypatch):
    assert _signal_at(bot, monkeypatch, "1HZ10V", 4) is True       # 04:30 inside 0-9
    assert _signal_at(bot, monkeypatch, "1HZ10V", 12) is False     # 12:30 outside
    assert _signal_at(bot, monkeypatch, "RDBEAR", 4) is False      # 04:30 outside 9-24
    assert _signal_at(bot, monkeypatch, "RDBEAR", 12) is True      # 12:30 inside


def test_bot_stats_report_the_windows(bot):
    s = bot.stats()
    assert s["trading_windows_utc"] == {"1HZ10V": [(0, 9)], "RDBEAR": [(9, 24)]}
    assert set(s["in_window_now"]) == {"1HZ10V", "RDBEAR"}

"""
Download 1-minute candles from Deriv for every symbol and date range found in
your trades CSV, and save them to one file: candles.csv

Usage (Windows PowerShell or any terminal, needs:  pip install websockets):
    python fetch_candles.py trades_rows_3.csv

No Deriv login or token is needed -- candles are public market data.
"""
import asyncio
import csv
import json
import sys

import websockets

# Deriv's new public market-data endpoint (no login) first, the old one as a fallback.
URLS = [
    "wss://api.derivws.com/trading/v1/options/ws/public",
    "wss://ws.derivws.com/websockets/v3?app_id=1089",
]
GRAN = 60
CHUNK = 2000                 # per-request maximum on Deriv's new API
BUFFER_BEFORE = 2 * 3600     # extra history before the first trade (the fit needs 30 candles)
BUFFER_AFTER = 600


def read_trades(path):
    spans = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["opened_at"])
            except (KeyError, ValueError, TypeError):
                continue
            sym = row["symbol"]
            lo, hi = spans.get(sym, (t, t))
            spans[sym] = (min(lo, t), max(hi, t))
    return spans


async def fetch_symbol(ws, symbol, start, end):
    """Deriv returns the NEWEST `count` candles up to `end` (max 2000 per
    request), so walk backwards from the end until `start` is covered."""
    out, cur_end, oldest_seen = {}, int(end), None
    while cur_end > start:
        await ws.send(json.dumps({
            "ticks_history": symbol, "style": "candles", "granularity": GRAN,
            "end": cur_end, "count": CHUNK,
        }))
        msg = json.loads(await ws.recv())
        if "error" in msg:
            raise RuntimeError(f"{symbol}: {msg['error'].get('message')}")
        candles = msg.get("candles") or []
        if not candles:
            break
        for c in candles:
            out[int(c["epoch"])] = c
        oldest = min(int(c["epoch"]) for c in candles)
        if oldest_seen is not None and oldest >= oldest_seen:
            break                                   # no progress: nothing older available
        oldest_seen = oldest
        cur_end = oldest - GRAN
        print(f"  {symbol}: {len(out)} candles so far", flush=True)
        await asyncio.sleep(0.2)
    return [out[k] for k in sorted(out) if k >= start]


async def main(trades_csv, urls=None, out_path="candles.csv"):
    spans = read_trades(trades_csv)
    if not spans:
        sys.exit("No trades with an opened_at column found in that file.")
    rows = 0
    ws_cm, last_err = None, None
    for url in (urls or URLS):
        try:
            print(f"Connecting to {url.split('?')[0]} ...", flush=True)
            ws_cm = websockets.connect(url, open_timeout=20)
            ws = await ws_cm.__aenter__()
            break
        except Exception as exc:  # noqa: BLE001
            last_err, ws_cm = exc, None
            print(f"  failed: {exc!r}", flush=True)
    if ws_cm is None:
        sys.exit(f"Could not connect to Deriv: {last_err!r}")
    try:
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["symbol", "epoch", "open", "high", "low", "close"])
            for sym, (lo, hi) in sorted(spans.items()):
                print(f"{sym}: downloading", flush=True)
                for c in await fetch_symbol(ws, sym, lo - BUFFER_BEFORE, hi + BUFFER_AFTER):
                    w.writerow([sym, c["epoch"], c["open"], c["high"], c["low"], c["close"]])
                    rows += 1
    finally:
        await ws_cm.__aexit__(None, None, None)
    print(f"Done: {rows} candles saved to {out_path}. Attach that file in the chat.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python fetch_candles.py trades_rows_3.csv")
    asyncio.run(main(sys.argv[1]))

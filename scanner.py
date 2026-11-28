#!/usr/bin/env python3
"""
Pin bar + wick sweep + lower-timeframe "picture 4" scanner (forex).

For every symbol and every (higher TF -> lower TF) pair in config.json:
  1. Last CLOSED higher-TF candle must be a pin bar (shadow >= pin_bar_shadow_pct of the candle range).
  2. That candle's wick must sweep a swing level (first candle to pass the level, close back on the
     original side). Levels are swing highs/lows: swing_left candles on the left, swing_right on the right.
  3. The lower-TF candles that form it must show "picture 4":
       - one candle in the middle (not first, not last) sweeps the lows of the candles before it and closes back above,
       - the LAST candle is a big-body candle closing beyond the highs of ALL earlier candles.
  Sell setups are the exact mirror image.
Alerts go to Telegram (once per candle). Run with --dry-run to only print.
"""
import argparse
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
import pandas as pd

TF_RULE = {"1m": "1min", "3m": "3min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
TF_DELTA = {
    "1m": pd.Timedelta(minutes=1),
    "3m": pd.Timedelta(minutes=3),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}
# Which raw download each timeframe is built from (yfinance has no 3m / 4h bars)
SOURCE_OF = {"1m": "1m", "3m": "1m", "15m": "1m", "1h": "1h", "4h": "1h", "1d": "1h"}


# ───────────────────────── data ─────────────────────────
def fetch(ticker, interval, days, retries=3):
    import yfinance as yf

    end = pd.Timestamp.now(tz="UTC")
    start = end - timedelta(days=days)
    for attempt in range(retries):
        try:
            df = yf.Ticker(ticker).history(
                interval=interval, start=start.to_pydatetime(), end=end.to_pydatetime(),
                auto_adjust=False, actions=False,
            )
            if df is not None and len(df):
                df = df[["Open", "High", "Low", "Close"]].dropna()
                df.columns = ["open", "high", "low", "close"]
                df.index = pd.DatetimeIndex(df.index)
                df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
                return df
        except Exception as exc:  # network / yahoo hiccup
            print(f"  fetch error {ticker} {interval}: {exc}")
        time.sleep(2 * (attempt + 1))
    return None


def resample_ohlc(df, tf, anchor_hour):
    """Resample to tf. Day / 4h bars are anchored at `anchor_hour` New York time (forex day = 17:00 NY)."""
    local = df.copy()
    local.index = df.index.tz_convert("America/New_York").tz_localize(None) - pd.Timedelta(hours=anchor_hour)
    out = local.resample(TF_RULE[tf]).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    idx = out.index + pd.Timedelta(hours=anchor_hour)
    out.index = idx.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
    out = out[out.index.notna()]
    out.index = out.index.tz_convert("UTC")
    return out


# ───────────────────────── logic ─────────────────────────
def mirror(o, h, l, c):
    """Mirror prices so that a SELL setup becomes a BUY setup (swap highs/lows, negate)."""
    return -o, -l, -h, -c


def atr14(h, l, c):
    prev_c = np.concatenate(([c[0]], c[:-1]))
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()


def is_bull_pin(o, h, l, c, shadow_pct):
    rng = h - l
    if rng <= 0:
        return False
    lower = min(o, c) - l
    upper = h - max(o, c)
    return lower / rng >= shadow_pct and lower > upper


def low_sweep(o, h, l, c, cfg):
    """
    Wick sweep of a swing LOW by the LAST bar. Returns (level, level_bar_index) or None.
      - swing low: lower than `swing_right` bars on the right, <= `swing_left` bars on the left
      - the FIRST bar to pass a level is its only sweep candidate; if it closes back above the level
        it is a sweep, otherwise (close beyond) it is a breakout. Either way the level is consumed.
    The deepest valid level is returned when several are swept at once.
    """
    n = len(l)
    L, R = cfg["swing_left"], cfg["swing_right"]
    min_bars, max_bars = cfg["level_min_bars"], cfg["level_max_bars"]
    max_levels = cfg["max_active_levels"]
    tol_mult = cfg["tolerance_atr_mult"]
    use_open = cfg["require_open_condition"]
    atr = atr14(h, l, c)

    levels = []  # [price, bar_index]
    best = None
    for i in range(n):
        best = None
        tol = tol_mult * atr[i]
        k = len(levels) - 1
        while k >= 0:
            lvl, lb = levels[k]
            age = i - lb
            expired = max_bars > 0 and age > max_bars
            crossed = l[i] < lvl + tol
            if crossed or expired:
                valid = (
                    crossed and not expired and c[i] > lvl
                    and (not use_open or o[i] > lvl) and age >= min_bars
                )
                if valid and (best is None or lvl < best[0]):
                    best = (lvl, lb)
                levels.pop(k)
            k -= 1
        p = i - R  # swing candidate confirmed on this bar
        if p - L >= 0 and l[p] < l[p + 1:i + 1].min() and l[p] <= l[p - L:p].min():
            if len(levels) >= max_levels:
                levels.pop(0)
            levels.append([l[p], p])
    return best


def bull_pattern(o, h, l, c, body_mult):
    """'Picture 4' (bullish) on the lower-TF candles that form one higher-TF candle."""
    n = len(c)
    if n < 3:
        return False
    last = n - 1
    if not c[last] > o[last]:
        return False
    if not c[last] > h[:last].max():  # close above the highs of ALL earlier candles
        return False
    avg_body = np.abs(c[:last] - o[:last]).mean()
    if body_mult > 0 and (c[last] - o[last]) < body_mult * avg_body:
        return False
    set_low = l.min()
    run_low = l[0]
    for k in range(1, last):  # sweeping candle: any candle except first and last
        if l[k] < run_low and c[k] > run_low and l[k] == set_low:
            return True
        run_low = min(run_low, l[k])
    return False


# ───────────────────────── scanning ─────────────────────────
def arrays(df):
    return (df["open"].to_numpy(float), df["high"].to_numpy(float),
            df["low"].to_numpy(float), df["close"].to_numpy(float))


def scan_pair(symbol, frames, raw, htf, ltf, cfg, now):
    df = frames[htf]
    d = TF_DELTA[htf]
    closed = df[df.index + d <= now]
    if len(closed) < 30:
        return []
    t0 = closed.index[-1]
    t1 = t0 + d
    if now - t1 > pd.Timedelta(minutes=cfg["max_signal_age_minutes"]):
        return []  # nothing new closed recently
    src_name = SOURCE_OF[htf]
    src = raw[src_name]
    if src.index[-1] + TF_DELTA[src_name] < t1 - TF_DELTA[src_name]:
        return []  # data for this candle not complete yet; retry on the next run

    sub = frames[ltf]
    sub = sub[(sub.index >= t0) & (sub.index < t1)]
    if len(sub) < 3:
        return []

    O, H, Lw, C = arrays(closed)
    sO, sH, sL, sC = arrays(sub)
    out = []
    for direction in cfg["directions"]:
        if direction == "buy":
            o, h, l, c = O, H, Lw, C
            so, sh, sl, sc = sO, sH, sL, sC
            sign = 1
        else:
            o, h, l, c = mirror(O, H, Lw, C)
            so, sh, sl, sc = mirror(sO, sH, sL, sC)
            sign = -1
        if not is_bull_pin(o[-1], h[-1], l[-1], c[-1], cfg["pin_bar_shadow_pct"] / 100.0):
            continue
        sweep = low_sweep(o, h, l, c, cfg)
        if sweep is None:
            continue
        if not bull_pattern(so, sh, sl, sc, cfg["breaker_body_mult"]):
            continue
        out.append({
            "symbol": symbol, "direction": direction, "htf": htf, "ltf": ltf,
            "candle_start": t0, "candle_close": t1,
            "level": sweep[0] * sign, "level_time": closed.index[sweep[1]],
            "invalidation": (Lw[-1] if direction == "buy" else H[-1]),
            "ltf_candles": len(sub),
        })
    return out


def fmt_price(x, symbol):
    return f"{x:.3f}" if "JPY" in symbol else f"{x:.5f}"


def build_message(s, tz):
    emoji = "🟢 BUY" if s["direction"] == "buy" else "🔴 SELL"
    t = s["candle_close"].tz_convert(tz).strftime("%Y-%m-%d %H:%M")
    lt = s["level_time"].tz_convert(tz).strftime("%Y-%m-%d %H:%M")
    side = "below the pin-bar low" if s["direction"] == "buy" else "above the pin-bar high"
    return (
        f"{emoji} setup  {s['symbol']}  {s['htf'].upper()}\n"
        f"Pin bar closed: {t} ({tz})\n"
        f"Swept level: {fmt_price(s['level'], s['symbol'])} (swing from {lt})\n"
        f"Lower TF: {s['ltf'].upper()} ({s['ltf_candles']} candles) - picture 4 confirmed\n"
        f"Setup is cancelled if price closes {side}: {fmt_price(s['invalidation'], s['symbol'])}"
    )


# ───────────────────────── state + telegram ─────────────────────────
def load_state(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(path, state, now):
    cutoff = now - pd.Timedelta(days=14)
    state = {k: v for k, v in state.items() if pd.Timestamp(v) >= cutoff}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)


def send_telegram(text):
    token = os.environ.get("TELEGRAM_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets missing - message NOT sent")
        return False
    import requests

    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat, "text": text}, timeout=20,
    )
    if r.status_code != 200:
        print("Telegram error:", r.text)
    return r.status_code == 200


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--dry-run", action="store_true", help="print signals only; no Telegram, no state change")
    ap.add_argument("--test-telegram", action="store_true", help="send one test message and exit")
    ap.add_argument("--now", default=None, help="override current time (UTC ISO), for testing")
    args = ap.parse_args()

    if args.test_telegram:
        ok = send_telegram("✅ Test message from the pin bar scanner")
        sys.exit(0 if ok else 1)

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    now = pd.Timestamp(args.now, tz="UTC") if args.now else pd.Timestamp.now(tz="UTC")
    anchor = cfg["day_anchor_ny_hour"]
    tz = cfg["display_timezone"]

    needed = sorted({t for pair in cfg["timeframe_pairs"] for t in pair})
    sources = sorted({SOURCE_OF[t] for t in needed})
    state = load_state(args.state)
    found = []

    for name, ticker in cfg["symbols"].items():
        print(f"{name}: downloading...")
        raw = {}
        for src in sources:
            days = cfg["minute_days"] if src == "1m" else cfg["hourly_days"]
            df = fetch(ticker, src, days)
            if df is not None:
                raw[src] = df
        frames = {t: resample_ohlc(raw[SOURCE_OF[t]], t, anchor) for t in needed if SOURCE_OF[t] in raw}
        for htf, ltf in cfg["timeframe_pairs"]:
            if htf not in frames or ltf not in frames:
                print(f"  skip {htf}->{ltf}: data missing")
                continue
            found += scan_pair(name, frames, raw, htf, ltf, cfg, now)

    print(f"{len(found)} signal(s) found")
    changed = False
    for s in found:
        key = f"{s['symbol']}|{s['htf']}|{s['candle_close'].isoformat()}|{s['direction']}"
        msg = build_message(s, tz)
        if args.dry_run:
            print(msg + "\n")
            continue
        if key in state:
            continue
        if send_telegram(msg):
            state[key] = now.isoformat()
            changed = True
    if changed or not os.path.exists(args.state):
        if not args.dry_run:
            save_state(args.state, state, now)


if __name__ == "__main__":
    main()

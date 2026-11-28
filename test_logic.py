"""Offline sanity tests for the scanner logic (no internet needed): python test_logic.py"""
import numpy as np
import pandas as pd

from scanner import bull_pattern, low_sweep, mirror, resample_ohlc, scan_pair, build_message

CFG = dict(swing_left=3, swing_right=3, level_min_bars=0, level_max_bars=0, max_active_levels=50,
           tolerance_atr_mult=0, require_open_condition=False)


def arr(rows):
    a = np.array(rows, float)  # columns: open, high, low, close
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


# picture 4: red, small green, red with long lower wick (sweep), big green closing above all highs
PIC4 = [(10.3, 10.6, 9.5, 9.6), (9.6, 10.0, 9.5, 9.9), (9.9, 10.0, 8.9, 9.7), (9.7, 10.9, 9.6, 10.8)]
# picture 2: slow fall, slow rise, no sweep
PIC2 = [(10.0, 10.1, 9.4, 9.5), (9.5, 9.55, 9.0, 9.1), (9.1, 9.7, 9.05, 9.6), (9.6, 10.4, 9.5, 10.3)]
# picture 3: bounce then sideways (last candle does not break all highs)
PIC3 = [(10.5, 10.9, 9.4, 9.5), (9.5, 10.1, 9.4, 10.0), (10.0, 10.2, 9.9, 10.0), (10.0, 10.5, 9.95, 10.4)]


def test_patterns():
    assert bull_pattern(*arr(PIC4), 1.0)
    assert not bull_pattern(*arr(PIC2), 1.0)
    assert not bull_pattern(*arr(PIC3), 1.0)
    # sell version: price-mirrored picture 4 (highs/lows swapped), scanner mirrors it back
    o, h, l, c = arr(PIC4)
    sell = (20 - o, 20 - l, 20 - h, 20 - c)
    assert not bull_pattern(*sell, 1.0)
    assert bull_pattern(*mirror(*sell), 1.0)
    # sweeping candle in the middle of a 5-candle set also works
    five = [PIC4[0], PIC4[1], (9.9, 10.0, 9.7, 9.8), PIC4[2], PIC4[3]]
    assert bull_pattern(*arr(five), 1.0)


def series(last):
    rows = []
    for i in range(30):
        low = 1.00 if i == 10 else 1.05
        rows.append((1.06, 1.07, low, 1.06))
    rows.append(last)
    return arr(rows)


def test_sweeps():
    o, h, l, c = series((1.04, 1.05, 0.995, 1.03))      # wick below 1.00, closes back above
    res = low_sweep(o, h, l, c, CFG)
    assert res is not None and abs(res[0] - 1.00) < 1e-9 and res[1] == 10
    o, h, l, c = series((1.04, 1.05, 0.98, 0.99))       # closes below the level: breakout, not a sweep
    assert low_sweep(o, h, l, c, CFG) is None
    o, h, l, c = series((1.04, 1.05, 1.01, 1.03))       # does not reach the level
    assert low_sweep(o, h, l, c, CFG) is None
    # level consumed by an earlier break: a later wick below it is NOT a sweep
    rows = [(1.06, 1.07, 1.00 if i == 10 else 1.05, 1.06) for i in range(30)]
    rows += [(1.04, 1.05, 0.98, 0.99), (1.0, 1.02, 0.99, 1.01), (1.0, 1.02, 0.97, 1.01)]
    assert low_sweep(*arr(rows), CFG) is None
    # sell side: swing HIGH at 3.00 swept by a wick to 3.005 that closes back below
    o, h, l, c = series((1.04, 1.05, 0.995, 1.03))
    sell = (2 - o, 2 - l, 2 - h, 2 - c)
    res = low_sweep(*mirror(*sell), CFG)
    assert res is not None and res[1] == 10


def test_resample():
    idx = pd.date_range("2026-11-23 22:00", "2026-11-25 21:00", freq="1h", tz="UTC")  # 17:00 NY (EST) boundaries
    df = pd.DataFrame({"open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0}, index=idx)
    d = resample_ohlc(df, "1d", 17)
    f = resample_ohlc(df, "4h", 17)
    assert len(d) == 2 and d.index[0] == pd.Timestamp("2026-11-23 22:00", tz="UTC")
    day0 = f[(f.index >= d.index[0]) & (f.index < d.index[0] + pd.Timedelta(days=1))]
    assert len(day0) == 6, len(day0)


def test_scan_pair():
    full = dict(CFG, pin_bar_shadow_pct=50, breaker_body_mult=1.0, directions=["buy", "sell"],
                max_signal_age_minutes=90)
    idx = pd.date_range("2026-11-24 00:00", periods=41, freq="1h", tz="UTC")
    rows = [(1.06, 1.07, 1.00 if i == 10 else 1.05, 1.06) for i in range(40)]
    rows.append((1.055, 1.06, 0.995, 1.058))              # pin bar that sweeps the 1.00 swing low
    htf = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    t0 = idx[-1]
    sub_idx = pd.date_range(t0, periods=4, freq="15min", tz="UTC")
    k = (1.06 - 0.995) / (10.9 - 8.9)
    ltf = pd.DataFrame([(0.995 + (x - 8.9) * k for x in row) for row in PIC4],
                       columns=["open", "high", "low", "close"], index=sub_idx)
    now = t0 + pd.Timedelta(hours=1, minutes=5)
    sigs = scan_pair("EURUSD", {"1h": htf, "15m": ltf}, {"1h": htf}, "1h", "15m", full, now)
    assert len(sigs) == 1 and sigs[0]["direction"] == "buy" and abs(sigs[0]["level"] - 1.00) < 1e-9
    print(build_message(sigs[0], "Asia/Tehran"))
    assert scan_pair("EURUSD", {"1h": htf, "15m": ltf}, {"1h": htf}, "1h", "15m", full, now + pd.Timedelta(hours=3)) == []


if __name__ == "__main__":
    test_patterns(); test_sweeps(); test_resample(); test_scan_pair()
    print("all tests passed")

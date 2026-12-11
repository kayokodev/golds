"""Technical indicators + candle building for the signal engines."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


def build_candles(ticks, interval_sec: int = 60) -> pd.DataFrame:
    """Convert (epoch, quote) ticks into OHLCV candles of interval_sec length."""
    if len(ticks) < 2:
        return pd.DataFrame()
    df = pd.DataFrame(ticks, columns=["epoch", "close"])
    bucket = (df["epoch"] // interval_sec) * interval_sec
    grouped = df.groupby(bucket)
    out = pd.DataFrame({
        "open": grouped["close"].first(),
        "high": grouped["close"].max(),
        "low": grouped["close"].min(),
        "close": grouped["close"].last(),
        "volume": grouped["close"].size(),
    })
    out.index.name = "time"
    return out


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    return mid - num_std * std, mid, mid + num_std * std


def support_resistance(df: pd.DataFrame, lookback: int = 100) -> tuple[float, float]:
    if df is None or len(df) < 5:
        return 0.0, 0.0
    window = df.tail(lookback)
    recent = window.tail(int(len(window) * 0.3))
    support = float(window["low"].min())
    resistance = float(window["high"].max())
    # local swings refinement
    swings_low = recent["low"].nsmallest(max(2, len(recent) // 5)).mean()
    swings_high = recent["high"].nlargest(max(2, len(recent) // 5)).mean()
    return min(support, swings_low), max(resistance, swings_high)


def trend_regime(df: pd.DataFrame) -> str:
    if df is None or len(df) < 60:
        return "range"
    close = df["close"]
    ema_fast, ema_slow, ema_trend = ema(close, 9), ema(close, 21), ema(close, 200)
    f, s, t = float(ema_fast.iloc[-1]), float(ema_slow.iloc[-1]), float(ema_trend.iloc[-1])
    px = float(close.iloc[-1])
    if f > s > t and px > t:
        return "up"
    if f < s < t and px < t:
        return "down"
    return "range"


def adx_di(df: pd.DataFrame, period: int = 14):
    """ADX + directional lines (Wilder's method).

    Returns (adx_series, plus_di_series, minus_di_series).
    +DI above -DI => buying pressure; -DI above +DI => selling pressure.
    """
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_s = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx_s, plus_di, minus_di


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index — trend strength (Wilder's method)."""
    return adx_di(df, period)[0]


def detect_patterns(df: pd.DataFrame) -> list[str]:
    """Simple candlestick pattern detection on the last few candles."""
    patterns = []
    if df is None or len(df) < 3:
        return patterns
    last = df.iloc[-1]
    prev = df.iloc[-2]
    body = abs(last["close"] - last["open"])
    range_ = (last["high"] - last["low"]) or 1e-9
    prev_body = abs(prev["close"] - prev["open"])
    if body / range_ < 0.25:
        patterns.append("doji")
    lower_wick = min(last["open"], last["close"]) - last["low"]
    if lower_wick > 2 * body and body > 0:
        patterns.append("hammer" if last["close"] >= last["open"] else "shooting_star")
    if last["close"] > last["open"] and prev["close"] < prev["open"] and last["close"] > prev["open"] and last["open"] < prev["close"]:
        patterns.append("bullish_engulfing")
    if last["close"] < last["open"] and prev["close"] > prev["open"] and last["close"] < prev["open"] and last["open"] > prev["close"]:
        patterns.append("bearish_engulfing")
    return patterns


def break_of_structure(df: pd.DataFrame, swing_lookback: int = 5,
                        min_break_pct: float = 0.0005) -> str:
    """Detect Break of Structure (BoS) — a price-action concept.

    Uses a fractal approach: a bar is a swing high if its high is the max
    within `swing_lookback` bars on each side. The most recent swing high
    and swing low act as structure levels. A close above the last swing high
    (by >= min_break_pct) = bullish BoS; below the last swing low = bearish.

    Optimized: only scans the recent tail (last 50 bars) for swings, not
    the entire history.
    """
    if df is None or len(df) < swing_lookback * 2 + 2:
        return "NEUTRAL"

    close = df["close"]
    high = df["high"]
    low = df["low"]
    last_close = float(close.iloc[-1])

    # Only look at the last ~60 bars for swing detection
    scan_end = len(df)
    scan_start = max(swing_lookback, scan_end - 60)

    swing_high_price = None
    swing_low_price = None

    for i in range(scan_start, scan_end - 1):
        h_window = high.iloc[i - swing_lookback:i + swing_lookback + 1]
        l_window = low.iloc[i - swing_lookback:i + swing_lookback + 1]
        if high.iloc[i] == h_window.max():
            swing_high_price = float(high.iloc[i])
        if low.iloc[i] == l_window.min():
            swing_low_price = float(low.iloc[i])

    if swing_high_price is None or swing_low_price is None:
        return "NEUTRAL"

    # Check if price breaks above the most recent swing high
    if last_close > swing_high_price and (last_close - swing_high_price) / swing_high_price >= min_break_pct:
        return "BUY"

    # Check if price breaks below the most recent swing low
    if last_close < swing_low_price and (swing_low_price - last_close) / swing_low_price >= min_break_pct:
        return "SELL"

    return "NEUTRAL"


def stochastic(df: pd.DataFrame, period: int = 14, k_smooth: int = 3, d_smooth: int = 3):
    """Stochastic oscillator — momentum comparing close to recent range.

    Returns (%K, %D). %K above 80 = overbought (SELL signal), below 20 = oversold (BUY).
    """
    high, low, close = df["high"], df["low"], df["close"]
    lowest_low = low.rolling(period).min()
    highest_high = high.rolling(period).max()
    rng = (highest_high - lowest_low).replace(0, np.nan)
    k = 100 * (close - lowest_low) / rng
    k_s = k.rolling(k_smooth).mean()
    d = k_s.rolling(d_smooth).mean()
    return k_s, d


def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Commodity Channel Index — measures deviation from typical price.

    Typical price = (high + low + close) / 3. Above +100 = overbought,
    below -100 = oversold. Designed for commodities like gold.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma = tp.rolling(period).mean()
    mean_dev = (tp - sma).abs().rolling(period).mean()
    return (tp - sma) / (mean_dev * 1.5).replace(0, np.nan)


def aroon(df: pd.DataFrame, period: int = 25):
    """Aroon Up/Down — trend strength and direction.

    Aroon Up > 70 = strong uptrend; Aroon Down > 70 = strong downtrend.
    Returns (aroon_up, aroon_down).
    """
    high, low = df["high"], df["low"]
    days = period
    high_idx = high.rolling(days + 1).apply(lambda x: x.argmax(), raw=True)
    low_idx = low.rolling(days + 1).apply(lambda x: x.argmin(), raw=True)
    age_up = days - high_idx
    age_down = days - low_idx
    aroon_up = 100 * (days - age_up) / days
    aroon_down = 100 * (days - age_down) / days
    return aroon_up, aroon_down


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0):
    """Supertrend — trend direction with bands. Returns a Series of 1.0 (up) / -1.0 (down)."""
    high, low, close = df["high"], df["low"], df["close"]
    hl2 = (high + low) / 2
    atr_val = atr(df, period)
    f1 = multiplier * atr_val
    f2 = -multiplier * atr_val

    # initial bands
    upper_band = hl2 + f1
    lower_band = hl2 + f2

    # direction arrays
    n = len(df)
    dir_arr = np.ones(n)
    trend = np.ones(n)

    for i in range(1, n):
        # update bands
        upper_band.iloc[i] = min(upper_band.iloc[i], max(upper_band.iloc[i - 1], high.iloc[i - 1])) if i > 1 else hl2.iloc[i] + f1.iloc[i]
        lower_band.iloc[i] = max(lower_band.iloc[i], min(lower_band.iloc[i - 1], low.iloc[i - 1])) if i > 1 else hl2.iloc[i] + f2.iloc[i]

        # direction
        if close.iloc[i] > upper_band.iloc[i - 1]:
            dir_arr[i] = 1.0
        elif close.iloc[i] < lower_band.iloc[i - 1]:
            dir_arr[i] = -1.0
        else:
            dir_arr[i] = dir_arr[i - 1]

        # trend
        if dir_arr[i] == 1.0:
            trend[i] = 1.0 if lower_band.iloc[i] >= lower_band.iloc[i - 1] else -1.0
        else:
            trend[i] = -1.0 if upper_band.iloc[i] <= upper_band.iloc[i - 1] else 1.0

    return pd.Series(trend, index=df.index)


def volatility_regime(atr_series: pd.Series, lookback: int = 50) -> str:
    """Classify current volatility regime from an ATR series.

    Uses percentile rank of the latest ATR within the lookback window.
    Returns 'LOW', 'NORMAL', or 'HIGH'.
    """
    if atr_series is None or len(atr_series) < lookback:
        return "NORMAL"
    window = atr_series.iloc[-lookback:]
    current = float(atr_series.iloc[-1])
    pct_rank = (window <= current).sum() / len(window)
    if pct_rank < 0.25:
        return "LOW"
    elif pct_rank > 0.75:
        return "HIGH"
    return "NORMAL"


def percent_rank(close: pd.Series, lookback: int = 100) -> float:
    """Percent rank of the current close within the lookback window (0-100).

    0 = lowest close in the window, 100 = highest.
    """
    if close is None or len(close) < lookback:
        return 50.0
    window = close.iloc[-lookback:]
    current = float(close.iloc[-1])
    return 100.0 * (window <= current).sum() / len(window)


def zscore(series: pd.Series, lookback: int = 50) -> pd.Series:
    """Rolling z-score: (value - rolling_mean) / rolling_std.

    Makes a series comparable across different price levels and volatility regimes.
    """
    mean = series.rolling(lookback).mean()
    std = series.rolling(lookback).std()
    return (series - mean) / std.replace(0, np.nan)


def atr_normalized_momentum(close: pd.Series, atr_series: pd.Series,
                            lookback: int = 50) -> pd.Series:
    """ATR-normalized momentum: return / rolling_mean(ATR).

    Makes momentum comparable across calm and volatile periods.
    Returns a Series where values > 0 = bullish momentum, < 0 = bearish.
    """
    returns = close.pct_change()
    atr_mean = atr_series.rolling(lookback).mean()
    return returns / atr_mean.replace(0, np.nan)


def atr_normalized_macd(hist: pd.Series, atr_series: pd.Series,
                        lookback: int = 50) -> pd.Series:
    """Normalize MACD histogram by average ATR for regime-independent comparison."""
    atr_mean = atr_series.rolling(lookback).mean()
    return hist / atr_mean.replace(0, np.nan)


@dataclass
class Signal:
    symbol: str
    direction: str      # BUY / SELL / HOLD
    confidence: float   # 0-100
    price: float
    reason: str
    meta: dict | None = None

    def as_dict(self):
        return {"symbol": self.symbol, "direction": self.direction,
                "confidence": self.confidence, "price": self.price, "reason": self.reason}

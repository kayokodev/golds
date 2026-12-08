"""Gold (XAU/USD) signal engine — Stochastic + MACD + EMA ensemble.

Vote factors: MACD momentum, Stochastic oscillator, EMA trend alignment,
EMA200 position, candlestick patterns.
Filters: ADX trend gate, DI direction filter, session filter (London+NY).
"""
import datetime as _dt

import pandas as pd

from config import config
from signals.indicators import (Signal, adx_di, atr, build_candles, detect_patterns,
                                 ema, macd, stochastic, support_resistance,
                                 trend_regime)


def _in_session(epoch: float, session_start: int, session_end: int) -> bool:
    """Check if a tick timestamp falls within the trading session (UTC hours)."""
    h = _dt.datetime.fromtimestamp(epoch, tz=_dt.timezone.utc).hour
    return session_start <= h < session_end


class GoldEngine:
    NAME = "GOLD"

    def __init__(self, adx_hold: float = 20.0, adx_strong: float = 25.0,
                 adx_boost: float = 1.3, adx_weak: float = 0.6,
                 use_di_filter: bool = True, fire_gate: float = 1.5,
                 strong_fire_gate: float = 2.5, session_filter: bool = True,
                 session_start: int = 8, session_end: int = 22,
                 stoch_buy: float = 18.0, stoch_sell: float = 82.0,
                 macd_hysteresis: float = 0.0005):
        self.adx_hold = adx_hold      # below this -> forced HOLD (no trade)
        self.adx_strong = adx_strong  # above this -> trend votes boosted
        self.adx_boost = adx_boost
        self.adx_weak = adx_weak      # between hold and strong -> dampen
        # DI direction filter: only trade in the direction of +DI/-DI pressure.
        self.use_di_filter = use_di_filter
        self.fire_gate = fire_gate        # min vote weight in moderate trends
        self.strong_fire_gate = strong_fire_gate  # min vote weight in strong trends
        # Session filter: only evaluate signals during London+NY hours (UTC).
        self.session_filter = session_filter
        self.session_start = session_start  # UTC hour
        self.session_end = session_end      # UTC hour
        # Hysteresis deadbands: factors need to cross a wider threshold to flip,
        # preventing rapid back-and-forth flipping near the boundary.
        self.stoch_buy = stoch_buy     # Stochastic < this -> BUY (was 20)
        self.stoch_sell = stoch_sell   # Stochastic > this -> SELL (was 80)
        self.macd_hysteresis = macd_hysteresis  # MACD hist deadband around 0

    def analyze(self, ticks) -> Signal:
        if len(ticks) < 30:
            price = ticks[-1][1] if ticks else 0.0
            return Signal(config.GOLD_SYMBOL, "HOLD", 0.0, price,
                          "Data minim, tunggu lebih banyak tick.")

        # Session filter: gold only trends meaningfully during London+NY hours.
        # Outside the session (Asian hours), the market is choppy — return HOLD.
        if self.session_filter:
            last_ts = ticks[-1][0]
            if not _in_session(last_ts, self.session_start, self.session_end):
                price = ticks[-1][1]
                return Signal(config.GOLD_SYMBOL, "HOLD", 5.0, price,
                              "Outside London/NY session — pasar sepi, hindari whipsaw.",
                              {"session": "OUTSIDE"})

        candles = build_candles(ticks, interval_sec=60)
        if len(candles) < 30:
            price = ticks[-1][1]
            return Signal(config.GOLD_SYMBOL, "HOLD", 0.0, price,
                          "Data candle kurang, tunggu kumpulan lebih panjang.")

        close = candles["close"]
        price = float(close.iloc[-1])
        ema9, ema21, ema200 = ema(close, 9), ema(close, 21), ema(close, 200)
        macd_line, signal_line, hist = macd(close)
        regime = trend_regime(candles)
        support, resistance = support_resistance(candles)
        adx_series, plus_di, minus_di = adx_di(candles)
        adx_val = float(adx_series.iloc[-1]) if len(candles) >= 30 else 0.0
        plus_di_val = float(plus_di.iloc[-1]) if len(candles) >= 30 else 0.0
        minus_di_val = float(minus_di.iloc[-1]) if len(candles) >= 30 else 0.0
        atr_val = float(atr(candles).iloc[-1]) if len(candles) >= 30 else 0.0

        votes = {"BUY": 0.0, "SELL": 0.0}
        breakdown = {}

        # 1) MACD momentum — with hysteresis deadband to avoid rapid sign flips
        hist_prev = float(hist.iloc[-2]) if len(hist) > 1 else 0.0
        hist_now = float(hist.iloc[-1])
        # Use the previous value's sign as the "anchor" to reduce flip-flopping
        if hist_now > self.macd_hysteresis:
            votes["BUY"] += 1.5 if hist_now > hist_prev else 0.8
            breakdown["MACD"] = "BUY"
        if hist_now < -self.macd_hysteresis:
            votes["SELL"] += 1.5 if hist_now < hist_prev else 0.8
            breakdown["MACD"] = "SELL"
        if abs(hist_now) <= self.macd_hysteresis:
            breakdown["MACD"] = "NEUTRAL"

        # 2) Stochastic oscillator — momentum vs recent range
        try:
            k_val, d_val = stochastic(candles)
            stoch_k = float(k_val.iloc[-1])
            if stoch_k < self.stoch_buy:
                votes["BUY"] += 1.0
                breakdown["Stochastic"] = "BUY"
            elif stoch_k > self.stoch_sell:
                votes["SELL"] += 1.0
                breakdown["Stochastic"] = "SELL"
            else:
                breakdown["Stochastic"] = "NEUTRAL"
        except Exception:
            breakdown["Stochastic"] = "NEUTRAL"

        # 2b) EMA trend alignment
        if ema9.iloc[-1] > ema21.iloc[-1] > ema200.iloc[-1]:
            votes["BUY"] += 1.5
            breakdown["EMA"] = "BUY"
        elif ema9.iloc[-1] < ema21.iloc[-1] < ema200.iloc[-1]:
            votes["SELL"] += 1.5
            breakdown["EMA"] = "SELL"
        else:
            breakdown["EMA"] = "NEUTRAL"
        # price vs EMA200
        if price > ema200.iloc[-1]:
            votes["BUY"] += 0.8
            breakdown["EMA200"] = "BUY"
        else:
            votes["SELL"] += 0.8
            breakdown["EMA200"] = "SELL"

        # 2c) Candlestick patterns
        patterns = detect_patterns(candles)
        if "bullish_engulfing" in patterns:
            votes["BUY"] += 0.8
            breakdown["Pattern"] = "BUY"
        elif "bearish_engulfing" in patterns:
            votes["SELL"] += 0.8
            breakdown["Pattern"] = "SELL"
        elif "hammer" in patterns:
            votes["BUY"] += 0.5
            breakdown["Pattern"] = "BUY"
        elif "shooting_star" in patterns:
            votes["SELL"] += 0.5
            breakdown["Pattern"] = "SELL"
        else:
            breakdown["Pattern"] = "NEUTRAL"

        # 3) ADX trend-strength filter: only trade when a real trend exists
        if adx_val < self.adx_hold:
            return Signal(config.GOLD_SYMBOL, "HOLD", 10.0, price,
                          f"ADX {adx_val:.0f} — pasar sideways, hindari whipsaw.",
                          {"adx": adx_val, "regime": regime,
                           "support": support, "resistance": resistance})
        if adx_val >= self.adx_strong:
            adx_factor = self.adx_boost
            breakdown["ADX"] = "STRONG"
        elif adx_val >= self.adx_hold:
            adx_factor = 1.0
            breakdown["ADX"] = "MODERATE"
        else:
            adx_factor = self.adx_weak
            breakdown["ADX"] = "WEAK"
        votes["BUY"] *= adx_factor
        votes["SELL"] *= adx_factor

        # 4) DI direction filter: trade only with the directional pressure.
        di_note = ""
        if self.use_di_filter:
            if plus_di_val > minus_di_val:
                votes["SELL"] *= 0.3
                di_note = f"+DI {plus_di_val:.0f} > -DI {minus_di_val:.0f} (buyers lead)"
                breakdown["DI"] = "BUY"
            elif minus_di_val > plus_di_val:
                votes["BUY"] *= 0.3
                di_note = f"-DI {minus_di_val:.0f} > +DI {plus_di_val:.0f} (sellers lead)"
                breakdown["DI"] = "SELL"
            else:
                di_note = f"+DI/-DI balanced ({plus_di_val:.0f}/{minus_di_val:.0f})"
                breakdown["DI"] = "NEUTRAL"

        total = votes["BUY"] + votes["SELL"]
        # Adaptive fire gate: require high conviction in strong trends,
        # lower threshold in moderate trends. This captures the high-gate
        # benefit during confirmed trends without going inactive in chop.
        effective_gate = self.strong_fire_gate if adx_val >= self.adx_strong else self.fire_gate
        if total < effective_gate:
            return Signal(config.GOLD_SYMBOL, "HOLD", min(40.0, total * 15), price,
                          f"Pasar sideways (regime: {regime}, ADX {adx_val:.0f}), tidak ada sinyal kuat.",
                          {"support": support, "resistance": resistance, "regime": regime,
                           "adx": adx_val, "votes": breakdown})

        direction = "BUY" if votes["BUY"] >= votes["SELL"] else "SELL"
        net = abs(votes["BUY"] - votes["SELL"])
        agreement = 0.5 + 0.5 * (net / total) if total > 0 else 0.5
        confidence = min(90.0, round(15.0 + net * 12.0 * agreement, 1))

        reason = (
            f"Regime {regime} (ADX {adx_val:.0f}); "
            f"MACD {'bullish' if hist_now > 0 else 'bearish'}; "
            f"Stochastic {stoch_k:.0f}."
        )
        if di_note:
            reason = f"{reason} DI: {di_note}."
        return Signal(config.GOLD_SYMBOL, direction, confidence, price, reason,
                      {"support": support, "resistance": resistance, "regime": regime,
                       "adx": adx_val, "atr": atr_val,
                       "plus_di": plus_di_val, "minus_di": minus_di_val,
                       "votes": breakdown})

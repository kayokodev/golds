"""Gold (XAU/USD) signal engine — Stochastic + MACD + EMA ensemble with
stationary price features.

Vote factors: MACD momentum, ATR-normalized MACD, Stochastic oscillator,
EMA trend alignment, Z-score EMA200 position, candlestick patterns,
percent-rank range context.
Filters: ADX trend gate, DI direction filter, session filter (London+NY),
         volatility-regime adaptive fire gate.
"""
import datetime as _dt

import pandas as pd

from config import config
from signals.indicators import (Signal, adx_di, atr, break_of_structure,
                                 build_candles, detect_patterns,
                                 ema, macd, stochastic, support_resistance,
                                 trend_regime, volatility_regime, percent_rank,
                                 zscore, atr_normalized_macd,
                                 atr_normalized_momentum)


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
                 macd_hysteresis: float = 0.0005,
                 bos_weight: float = 0.0,
                 bos_swing_lookback: int = 5,
                 bos_min_break_pct: float = 0.0005,
                 use_stationary: bool = True,
                 use_norm_macd: bool = False,
                 use_zscore_ema: bool = False,
                 use_pct_rank: bool = False,
                 vol_gate_low: float = 1.5,
                 vol_gate_normal: float = 1.5,
                 vol_gate_high: float = 2.5,
                 pct_rank_extreme: float = 90.0,
                 zscore_ema_threshold: float = 0.5):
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
        # Break of Structure: weight, swing lookback, and break threshold.
        # bos_weight=0 disables BoS entirely.
        self.bos_weight = bos_weight
        self.bos_swing_lookback = bos_swing_lookback
        self.bos_min_break_pct = bos_min_break_pct
        # Stationary price features
        self.use_stationary = use_stationary
        self.use_norm_macd = use_norm_macd
        self.use_zscore_ema = use_zscore_ema
        self.use_pct_rank = use_pct_rank
        # Adaptive fire gate multipliers by volatility regime
        self.vol_gate_low = vol_gate_low      # low-vol: looser gate
        self.vol_gate_normal = vol_gate_normal  # normal: default gate
        self.vol_gate_high = vol_gate_high    # high-vol: tighter gate
        # Percent-rank extreme threshold (above = overextended)
        self.pct_rank_extreme = pct_rank_extreme
        # Z-score threshold for EMA200 distance vote
        self.zscore_ema_threshold = zscore_ema_threshold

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
        atr_series = atr(candles)
        atr_val = float(atr_series.iloc[-1]) if len(candles) >= 30 else 0.0

        # --- Stationary price features ---
        vol_regime = "NORMAL"
        pct_rank_val = 50.0
        zscore_ema_val = 0.0
        norm_macd_val = 0.0
        if self.use_stationary and len(candles) >= 50:
            vol_regime = volatility_regime(atr_series, lookback=50)
            pct_rank_val = percent_rank(close, lookback=100)
            # Z-score of price distance from EMA200
            ema200_dist = close - ema200
            zscore_ema_series = zscore(ema200_dist, lookback=50)
            zscore_ema_val = float(zscore_ema_series.iloc[-1]) if pd.notna(zscore_ema_series.iloc[-1]) else 0.0
            # ATR-normalized MACD for regime-independent momentum
            norm_macd_series = atr_normalized_macd(hist, atr_series, lookback=50)
            norm_macd_val = float(norm_macd_series.iloc[-1]) if pd.notna(norm_macd_series.iloc[-1]) else 0.0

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

        # 1b) ATR-normalized MACD — regime-independent momentum vote
        # Only fires when normalized MACD is strongly positive/negative
        if self.use_stationary and self.use_norm_macd and len(candles) >= 50:
            norm_macd_threshold = 0.0002  # ~0.02% of ATR per bar
            if norm_macd_val > norm_macd_threshold:
                votes["BUY"] += 0.8
                breakdown["NormMACD"] = "BUY"
            elif norm_macd_val < -norm_macd_threshold:
                votes["SELL"] += 0.8
                breakdown["NormMACD"] = "SELL"
            else:
                breakdown["NormMACD"] = "NEUTRAL"
        else:
            breakdown["NormMACD"] = "NEUTRAL"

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
        # price vs EMA200 — using z-score for regime-adjusted vote
        # z-score > threshold => meaningfully above EMA200 (BUY)
        # z-score < -threshold => meaningfully below EMA200 (SELL)
        # near zero => NEUTRAL (don't vote)
        if self.use_stationary and self.use_zscore_ema and len(candles) >= 50:
            if zscore_ema_val > self.zscore_ema_threshold:
                votes["BUY"] += 0.8
                breakdown["EMA200"] = "BUY"
            elif zscore_ema_val < -self.zscore_ema_threshold:
                votes["SELL"] += 0.8
                breakdown["EMA200"] = "SELL"
            else:
                breakdown["EMA200"] = "NEUTRAL"
        else:
            if price > ema200.iloc[-1]:
                votes["BUY"] += 0.8
                breakdown["EMA200"] = "BUY"
            else:
                votes["SELL"] += 0.8
                breakdown["EMA200"] = "SELL"

        # 2e) Percent-rank range context — overextended price mean-reversion warning
        # If price is at extreme percentile (>90 = near top of range),
        # add a small SELL counter-vote to discourage chasing extended prices.
        if self.use_stationary and self.use_pct_rank and len(candles) >= 50:
            if pct_rank_val >= self.pct_rank_extreme:
                votes["SELL"] += 0.3
                breakdown["PctRank"] = "SELL"
            elif pct_rank_val <= (100 - self.pct_rank_extreme):
                votes["BUY"] += 0.3
                breakdown["PctRank"] = "BUY"
            else:
                breakdown["PctRank"] = "NEUTRAL"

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

        # 2d) Break of Structure (BoS) — price-action break of recent swing high/low
        if self.bos_weight > 0:
            bos = break_of_structure(candles, swing_lookback=self.bos_swing_lookback,
                                      min_break_pct=self.bos_min_break_pct)
            if bos == "BUY":
                votes["BUY"] += self.bos_weight
                breakdown["BoS"] = "BUY"
            elif bos == "SELL":
                votes["SELL"] += self.bos_weight
                breakdown["BoS"] = "SELL"
            else:
                breakdown["BoS"] = "NEUTRAL"
        else:
            breakdown["BoS"] = "NEUTRAL"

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
        # Adaptive fire gate: adjust threshold by trend strength AND volatility regime.
        # - Strong trend (ADX >= strong): require higher conviction
        # - High volatility: raise gate (more selective, avoid whipsaw in chaos)
        # - Low volatility: lower gate (trends are cleaner, easier to confirm)
        if self.use_stationary and len(candles) >= 50:
            if vol_regime == "HIGH":
                vol_gate = self.vol_gate_high
            elif vol_regime == "LOW":
                vol_gate = self.vol_gate_low
            else:
                vol_gate = self.vol_gate_normal
        else:
            vol_gate = self.vol_gate_normal

        base_gate = self.strong_fire_gate if adx_val >= self.adx_strong else self.fire_gate
        effective_gate = base_gate * vol_gate
        if total < effective_gate:
            return Signal(config.GOLD_SYMBOL, "HOLD", min(40.0, total * 15), price,
                          f"Pasar sideways (regime: {regime}, ADX {adx_val:.0f}, vol: {vol_regime}), tidak ada sinyal kuat.",
                          {"support": support, "resistance": resistance, "regime": regime,
                           "adx": adx_val, "vol_regime": vol_regime, "votes": breakdown})

        direction = "BUY" if votes["BUY"] >= votes["SELL"] else "SELL"
        net = abs(votes["BUY"] - votes["SELL"])
        agreement = 0.5 + 0.5 * (net / total) if total > 0 else 0.5
        confidence = min(90.0, round(15.0 + net * 12.0 * agreement, 1))

        reason = (
            f"Regime {regime} (ADX {adx_val:.0f}, vol: {vol_regime}); "
            f"MACD {'bullish' if hist_now > 0 else 'bearish'}; "
            f"Stochastic {stoch_k:.0f}; "
            f"Range {pct_rank_val:.0f}%."
        )
        if di_note:
            reason = f"{reason} DI: {di_note}."
        return Signal(config.GOLD_SYMBOL, direction, confidence, price, reason,
                      {"support": support, "resistance": resistance, "regime": regime,
                       "adx": adx_val, "atr": atr_val,
                       "plus_di": plus_di_val, "minus_di": minus_di_val,
                       "vol_regime": vol_regime, "pct_rank": pct_rank_val,
                       "zscore_ema": zscore_ema_val,
                       "votes": breakdown})

"""
JD10 V7.2 signal engine — candle-based multi-timeframe jump strategy.

Pipeline: H1 direction → M15 breakout/reentry + squeeze/regime filter →
M5 BBMA execution + post-jump continuation/anti-chase → TDI → quality → ATR risk.

NOTE: JD10 is a random synthetic index. This strategy has NO directional edge
on real JD10 data (validated by backtest: all configs lose, PF 0.00). It is
wired up per user request but remains monitor-only by default (JD10_PUSH_SIGNALS=0).
"""
import numpy as np
import pandas as pd

from config import config
from signals.indicators import Signal

# === V7.2 parameters ===
TF_H1 = 3600
TF_M15 = 900
TF_M5 = 300

H1_MIN_BODY = 0.60
H1_MIN_CLOSE_POSITION = 0.70
H1_LOOKBACK = 30

M15_MIN_BODY = 0.45
M15_REENTRY_TIMEOUT = 8
M15_SQUEEZE_MAX_WIDTH_ATR = 1.60

M5_MIN_BODY = 0.35
M5_CLOSE_POSITION = 0.60
M5_EXECUTION_TIMEOUT = 12

JUMP_SPIKE_ATR_MULT = 2.20
EXTREME_JUMP_ATR_MULT = 2.80
JUMP_COOLDOWN_CANDLES = 1

BB_PERIOD = 20
BB_STD = 2
TDI_RSI = 13
TDI_GREEN = 2
TDI_RED = 7
TDI_YELLOW = 34
ATR_PERIOD = 14

SL_BUFFER_ATR = 0.20
MIN_SL_ATR = 1.40
MAX_SL_ATR = 2.20
TP_RR = 1.40
SWING_LOOKBACK = 10

MIN_SETUP_QUALITY = 80
CONF_CAP = 60.0


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all V7.2 indicators on a candle DataFrame."""
    df = df.copy()
    df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['bb_mid'] = df['close'].rolling(BB_PERIOD).mean()
    std = df['close'].rolling(BB_PERIOD).std(ddof=0)
    df['bb_upper'] = df['bb_mid'] + BB_STD * std
    df['bb_lower'] = df['bb_mid'] - BB_STD * std
    df['ma5_high'] = df['high'].rolling(5).mean()
    df['ma5_low'] = df['low'].rolling(5).mean()
    df['ma10_high'] = df['high'].rolling(10).mean()
    df['ma10_low'] = df['low'].rolling(10).mean()
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/ATR_PERIOD, adjust=False).mean()
    df['range'] = df['high'] - df['low']
    df['range_atr'] = df['range'] / df['atr'].replace(0, np.nan)
    df['bb_width_atr'] = (df['bb_upper'] - df['bb_lower']) / df['atr'].replace(0, np.nan)

    # TDI
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/TDI_RSI, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/TDI_RSI, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi'] = (100 - (100 / (1 + rs))).replace([np.inf, -np.inf], np.nan).fillna(50)
    df['tdi_green'] = df['rsi'].rolling(TDI_GREEN).mean()
    df['tdi_red'] = df['rsi'].rolling(TDI_RED).mean()
    df['tdi_yellow'] = df['rsi'].rolling(TDI_YELLOW).mean()
    return df


class JD10Engine:
    """V7.2 candle-based JD10 engine.

    Takes a dict of candle DataFrames: {"H1": df, "M15": df, "M5": df}.
    Each DataFrame must have columns: epoch, open, high, low, close.
    """

    NAME = "JD10"

    def __init__(self, min_quality: int = MIN_SETUP_QUALITY):
        self.min_quality = min_quality

    def analyze(self, candles: dict) -> Signal:
        if not candles or candles.get('H1') is None or candles.get('M15') is None or candles.get('M5') is None:
            return Signal(config.JD10_SYMBOL, "HOLD", 0.0, 0.0,
                          "Data candle JD10 belum tersedia — tunggu fetch Deriv.")

        h1 = _enrich(candles['H1'])
        m15 = _enrich(candles['M15'])
        m5 = _enrich(candles['M5'])

        if len(h1) < 60 or len(m15) < 60 or len(m5) < 25:
            price = float(m5.iloc[-1]['close']) if len(m5) else 0.0
            return Signal(config.JD10_SYMBOL, "HOLD", 0.0, price,
                          "Data candle minim, tunggu lebih banyak data.")

        # Get the latest epoch across all timeframes
        latest_m5_epoch = int(m5.iloc[-1]['epoch'])

        # --- H1 direction ---
        bias = None
        start = max(1, len(h1) - H1_LOOKBACK)
        for j in range(len(h1) - 1, start - 1, -1):
            candidate = self._h1_breakout(h1.iloc[:j+1])
            if candidate:
                if not self._h1_invalidated(h1, candidate[0]):
                    bias = candidate
                break

        if not bias:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 10.0, price,
                          "Tidak ada arah H1 yang jelas — tunggu breakout.")

        direction, bias_epoch, anchor = bias

        # --- M15 breakout ---
        m15_full = m15[m15['epoch'] >= bias_epoch + TF_H1]
        if len(m15_full) == 0:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 10.0, price,
                          "Tidak ada M15 setelah arah H1.")
        breakout = self._m15_find_breakout(m15_full, bias_epoch, direction)
        if not breakout:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 10.0, price,
                          "Tidak ada breakout M15 setelah arah H1.")

        # --- M15 reentry (touch-only to allow trades) ---
        m15_after = m15[m15['epoch'] >= breakout]
        reentry_epoch = None
        if len(m15_after) <= M15_REENTRY_TIMEOUT:
            for _, hc in m15_after.iterrows():
                if self._m15_reentry(hc, direction):
                    reentry_epoch = int(hc['epoch'])
                    break

        if reentry_epoch is None:
            reentry_epoch = breakout  # fallback: skip reentry

        # --- JumpRegimeFilter: M15 regime check ---
        m15_hist = m15[m15['epoch'] <= latest_m5_epoch].iloc[-40:]
        regime_ok, regime_reason, regime_pts = self._m15_regime(m15_hist)
        if not regime_ok:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          f"Regime filter: {regime_reason}")

        # --- M5 execution window ---
        m5_hist = m5[m5['epoch'] <= latest_m5_epoch]
        m5_after = m5_hist[m5_hist['epoch'] >= reentry_epoch]
        if len(m5_after) > M5_EXECUTION_TIMEOUT:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          "M5 execution timeout.")

        valid, reason = self._m5_execute(m5_hist, direction)
        if not valid:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          f"M5 BBMA: {reason}")

        # --- JumpRegimeFilter: M5 post-jump ---
        jump_ok, jump_reason, jump_pts = self._m5_post_jump(m5_hist.iloc[-25:], direction)
        if not jump_ok:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          f"Jump filter: {jump_reason}")

        # --- TDI ---
        tdi_ok, tdi_reason, tdi_pts = self._tdi(m15_hist, direction)
        if not tdi_ok:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          f"TDI: {tdi_reason}")

        # --- Quality ---
        quality = self._quality(h1, m15_hist, m5_hist.iloc[-25:], direction, tdi_pts, regime_pts + jump_pts)
        if quality < self.min_quality:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 20.0, price,
                          f"Quality {quality}/{self.min_quality} terlalu rendah.")

        # --- Risk ---
        risk = self._risk(m5_hist.iloc[-25:], direction)
        if risk is None:
            price = float(m5.iloc[-1]['close'])
            return Signal(config.JD10_SYMBOL, "HOLD", 15.0, price,
                          "ATR tidak valid.")

        price = float(m5.iloc[-1]['close'])
        # Honest calibration: cap confidence low (JD10 is random)
        confidence = float(min(CONF_CAP, round(15.0 + quality * 0.4, 1)))
        reason_txt = (
            f"H1 {direction}; M15 breakout+reentry; M5 BBMA confirmed; "
            f"TDI {tdi_reason}; jump {jump_reason}; quality {quality}/100."
        )
        return Signal(config.JD10_SYMBOL, direction, confidence, price, reason_txt,
                      {"quality": quality, "sl": risk['sl'], "tp": risk['tp'],
                       "atr": risk['atr'], "rr": TP_RR, "bias_epoch": bias_epoch})

    # === Pipeline steps ===

    @staticmethod
    def _h1_breakout(df):
        if len(df) < 60:
            return None
        c = df.iloc[-1]
        p = df.iloc[-2]
        cr = c['high'] - c['low']
        if cr <= 0:
            return None
        body = abs(c['close'] - c['open']) / cr
        buy_cp = (c['close'] - c['low']) / cr
        sell_cp = (c['high'] - c['close']) / cr
        if body < H1_MIN_BODY:
            return None
        bullish = (c['close'] > c['open']
                   and ((p['close'] <= p['ema50'] and c['close'] > c['ema50'])
                        or (p['close'] <= p['bb_mid'] and c['close'] > c['bb_mid']))
                   and c['close'] > c['ema50']
                   and c['close'] > c['bb_mid']
                   and buy_cp >= H1_MIN_CLOSE_POSITION)
        bearish = (c['close'] < c['open']
                   and ((p['close'] >= p['ema50'] and c['close'] < c['ema50'])
                        or (p['close'] >= p['bb_mid'] and c['close'] < c['bb_mid']))
                   and c['close'] < c['ema50']
                   and c['close'] < c['bb_mid']
                   and sell_cp >= H1_MIN_CLOSE_POSITION)
        if bullish:
            return ('BUY', int(c['epoch']), float(c['close']))
        if bearish:
            return ('SELL', int(c['epoch']), float(c['close']))
        return None

    @staticmethod
    def _h1_invalidated(df, direction):
        c = df.iloc[-1]
        if direction == 'BUY':
            return c['close'] < c['ema50'] and c['close'] < c['bb_mid']
        return c['close'] > c['ema50'] and c['close'] > c['bb_mid']

    @staticmethod
    def _m15_find_breakout(df, bias_epoch, bias_direction):
        eligible = df[df['epoch'] >= bias_epoch + TF_H1]
        if eligible.empty:
            return None
        for _, c in eligible.iloc[::-1].iterrows():
            cr = c['high'] - c['low']
            if cr <= 0:
                continue
            body = abs(c['close'] - c['open']) / cr
            if body < M15_MIN_BODY:
                continue
            if bias_direction == 'BUY':
                valid = c['close'] > c['ema50'] and c['close'] > c['open']
            else:
                valid = c['close'] < c['ema50'] and c['close'] < c['open']
            if valid:
                return int(c['epoch'])
        return None

    @staticmethod
    def _m15_reentry(candle, direction):
        zone_low = min(candle['ema50'], candle['bb_mid'])
        zone_high = max(candle['ema50'], candle['bb_mid'])
        touched = candle['low'] <= zone_high and candle['high'] >= zone_low
        if not touched:
            return False
        if direction == 'BUY':
            return candle['close'] > candle['open'] and candle['close'] >= zone_low
        return candle['close'] < candle['open'] and candle['close'] <= zone_high

    @staticmethod
    def _m15_regime(df_m15):
        c = df_m15.iloc[-1]
        width_atr = c.get('bb_width_atr', np.nan)
        if pd.notna(width_atr) and width_atr < M15_SQUEEZE_MAX_WIDTH_ATR:
            return False, f"M15 BB squeeze ({width_atr:.2f}x ATR)", 0
        range_atr = c.get('range_atr', np.nan)
        if pd.notna(range_atr) and range_atr >= EXTREME_JUMP_ATR_MULT:
            return False, f"M15 extreme jump spike ({range_atr:.2f}x ATR)", 0
        return True, "M15 regime clear", 5

    @staticmethod
    def _m5_execute(df, direction):
        if len(df) < 25:
            return False, 'Insufficient M5 candles'
        c = df.iloc[-1]
        p = df.iloc[-2]
        required = ['ma5_high', 'ma10_high', 'bb_upper', 'ma5_low', 'ma10_low', 'bb_lower']
        if any(pd.isna(c[col]) for col in required):
            return False, 'M5 indicators warming up'
        cr = c['high'] - c['low']
        if cr <= 0:
            return False, 'Invalid candle range'
        body = abs(c['close'] - c['open']) / cr
        if body < M5_MIN_BODY:
            return False, 'Weak M5 candle'
        if direction == 'BUY':
            if c['ma5_high'] > c['bb_upper']:
                return False, 'BBMA Extreme Top BB detected'
            cp = (c['close'] - c['low']) / cr
            valid = (c['close'] > c['open']
                     and c['close'] > c['ma5_high']
                     and c['close'] > c['ma10_high']
                     and cp >= M5_CLOSE_POSITION
                     and p['close'] <= p['ma5_high'])
        else:
            if c['ma5_low'] < c['bb_lower']:
                return False, 'BBMA Extreme Bottom BB detected'
            cp = (c['high'] - c['close']) / cr
            valid = (c['close'] < c['open']
                     and c['close'] < c['ma5_low']
                     and c['close'] < c['ma10_low']
                     and cp >= M5_CLOSE_POSITION
                     and p['close'] >= p['ma5_low'])
        if not valid:
            return False, 'BBMA trigger not confirmed'
        return True, 'BBMA MA5/MA10 confirmed'

    @staticmethod
    def _m5_post_jump(df_m5, direction):
        if len(df_m5) < 5:
            return True, 'Insufficient M5 history for jump check', 0
        c = df_m5.iloc[-1]
        p = df_m5.iloc[-2]
        p2 = df_m5.iloc[-3]
        c_ra = c.get('range_atr', 0.0)
        p_ra = p.get('range_atr', 0.0)
        p2_ra = p2.get('range_atr', 0.0)

        if pd.notna(c_ra) and c_ra >= EXTREME_JUMP_ATR_MULT:
            return False, f'Anti-chase: current M5 jump too large ({c_ra:.2f}x ATR)', -10

        recent_jump = (
            (pd.notna(p_ra) and p_ra >= JUMP_SPIKE_ATR_MULT)
            or (JUMP_COOLDOWN_CANDLES >= 2 and pd.notna(p2_ra) and p2_ra >= JUMP_SPIKE_ATR_MULT)
        )

        if recent_jump:
            if direction == 'BUY':
                p_bearish = (p['close'] < p['open']) and (p_ra >= JUMP_SPIKE_ATR_MULT)
                if p_bearish and c['close'] > c['open'] and c['close'] > p['close']:
                    return True, 'Post-jump bullish recovery confirmed', 10
                if (p['close'] > p['open']) and (c['close'] < c['open']) and (p['high'] > p['bb_upper']):
                    return False, 'Post-jump exhaustion / reversal risk', -10
                return True, 'Post-jump continuation after cooldown', 5
            else:
                p_bullish = (p['close'] > p['open']) and (p_ra >= JUMP_SPIKE_ATR_MULT)
                if p_bullish and c['close'] < c['open'] and c['close'] < p['close']:
                    return True, 'Post-jump bearish recovery confirmed', 10
                if (p['close'] < p['open']) and (c['close'] > c['open']) and (p['low'] < p['bb_lower']):
                    return False, 'Post-jump exhaustion / reversal risk', -10
                return True, 'Post-jump continuation after cooldown', 5
        return True, 'Normal volatility rhythm', 0

    @staticmethod
    def _tdi(df, direction):
        if len(df) < 40:
            return False, 'Insufficient TDI data', 0
        c = df.iloc[-1]
        p = df.iloc[-2]
        green = c['tdi_green']
        red = c['tdi_red']
        yellow = c['tdi_yellow']
        if any(pd.isna(x) for x in [green, red, yellow]):
            return False, 'TDI unavailable', 0
        if direction == 'BUY':
            opposite = green < red - 8 and green < yellow - 8
            continuation = green >= red
            fresh_cross = p['tdi_green'] <= p['tdi_red'] and green > red
        else:
            opposite = green > red + 8 and green > yellow + 8
            continuation = green <= red
            fresh_cross = p['tdi_green'] >= p['tdi_red'] and green < red
        if opposite:
            return False, 'TDI strongly opposite', 0
        if fresh_cross:
            return True, 'TDI fresh confirmation', 15
        if continuation:
            return True, 'TDI continuation', 10
        return True, 'TDI neutral soft confirmation', 3

    @staticmethod
    def _quality(h1_df, m15_df, m5_df, direction, tdi_pts, jump_pts):
        score = 0
        h = h1_df.iloc[-1]
        m = m15_df.iloc[-1]
        e = m5_df.iloc[-1]
        cr = e['high'] - e['low']
        m5_body = abs(e['close'] - e['open']) / cr if cr > 0 else 0
        if direction == 'BUY':
            if h['close'] > h['ema50']: score += 15
            if h['close'] > h['bb_mid']: score += 10
            if m['close'] > m['ema50']: score += 10
            if m['close'] > m['bb_mid']: score += 10
            if e['close'] > e['ma10_high']: score += 10
            if e['close'] > e['bb_mid']: score += 5
        else:
            if h['close'] < h['ema50']: score += 15
            if h['close'] < h['bb_mid']: score += 10
            if m['close'] < m['ema50']: score += 10
            if m['close'] < m['bb_mid']: score += 10
            if e['close'] < e['ma10_low']: score += 10
            if e['close'] < e['bb_mid']: score += 5
        if m5_body >= 0.50:
            score += 10
        elif m5_body >= M5_MIN_BODY:
            score += 5
        score += 15
        score += tdi_pts
        score += jump_pts
        return min(score, 100)

    @staticmethod
    def _risk(df, direction):
        c = df.iloc[-1]
        entry = float(c['close'])
        atr = float(c['atr'])
        if not np.isfinite(atr) or atr <= 0:
            return None
        recent = df.iloc[-SWING_LOOKBACK:]
        if direction == 'BUY':
            swing = float(recent['low'].min())
            raw = entry - (swing - SL_BUFFER_ATR * atr)
        else:
            swing = float(recent['high'].max())
            raw = (swing + SL_BUFFER_ATR * atr) - entry
        distance = min(max(raw, MIN_SL_ATR * atr), MAX_SL_ATR * atr)
        if direction == 'BUY':
            sl = entry - distance
            tp = entry + distance * TP_RR
        else:
            sl = entry + distance
            tp = entry - distance * TP_RR
        return {'entry': entry, 'sl': float(sl), 'tp': float(tp), 'rr': TP_RR, 'atr': atr}

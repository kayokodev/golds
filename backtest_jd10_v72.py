#!/usr/bin/env python3
"""
Backtest for JD10 V7.2 strategy (mom's upgraded JD10 bot).
Adds: JumpRegimeFilter (squeeze/anti-chase), tighter SL/TP (1.4-2.2 ATR, 1.4 RR),
fixed-risk lot sizing, stale alert.

Data: Deriv JD10 candles at H1/M15/M5 fetched via WebSocket.
"""
import json
import time
import websocket
import numpy as np
import pandas as pd

# === Config (from V7.2) ===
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
STALE_ALERT_SECONDS = 2400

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

COST_PCT = 0.5
MIN_SETUP_QUALITY = 80

SYMBOL = "JD10"
WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"


def fetch_jd10_candles(granularity, count=2000):
    ws = websocket.create_connection(WS_URL, timeout=20)
    payload = {
        'ticks_history': SYMBOL,
        'adjust_start_time': 1,
        'count': count,
        'end': 'latest',
        'style': 'candles',
        'granularity': granularity,
    }
    ws.send(json.dumps(payload))
    resp = json.loads(ws.recv())
    ws.close()
    if resp.get('error'):
        raise RuntimeError(f"Deriv error: {resp['error']}")
    candles = resp.get('candles', [])
    df = pd.DataFrame(candles)
    df['epoch'] = df['epoch'].astype(int)
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)
    df = df.sort_values('epoch').reset_index(drop=True)
    current_time = int(time.time())
    df = df[df['epoch'] + granularity <= current_time].copy()
    return df


def calculate_rsi(series, period=13):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.replace([np.inf, -np.inf], np.nan).fillna(50)


def enrich(df):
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
    # V7.2 additions
    df['range'] = df['high'] - df['low']
    df['range_atr'] = df['range'] / df['atr'].replace(0, np.nan)
    df['bb_width_atr'] = (df['bb_upper'] - df['bb_lower']) / df['atr'].replace(0, np.nan)
    df['rsi'] = calculate_rsi(df['close'], TDI_RSI)
    df['tdi_green'] = df['rsi'].rolling(TDI_GREEN).mean()
    df['tdi_red'] = df['rsi'].rolling(TDI_RED).mean()
    df['tdi_yellow'] = df['rsi'].rolling(TDI_YELLOW).mean()
    return df


# === H1 Direction ===
class H1Direction:
    @staticmethod
    def detect_breakout(df):
        if len(df) < 60:
            return None
        c = df.iloc[-1]
        p = df.iloc[-2]
        cr = c['high'] - c['low']
        if cr <= 0:
            return None
        body_ratio = abs(c['close'] - c['open']) / cr
        buy_cp = (c['close'] - c['low']) / cr
        sell_cp = (c['high'] - c['close']) / cr
        if body_ratio < H1_MIN_BODY:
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
    def invalidated(df, direction):
        c = df.iloc[-1]
        if direction == 'BUY':
            return c['close'] < c['ema50'] and c['close'] < c['bb_mid']
        return c['close'] > c['ema50'] and c['close'] > c['bb_mid']


# === JumpRegimeFilter ===
class JumpRegimeFilter:
    @staticmethod
    def check_m15_regime(df_m15):
        c = df_m15.iloc[-1]
        width_atr = c.get('bb_width_atr', np.nan)
        if pd.notna(width_atr) and width_atr < M15_SQUEEZE_MAX_WIDTH_ATR:
            return False, f"M15 BB squeeze ({width_atr:.2f}x ATR)", 0
        range_atr = c.get('range_atr', np.nan)
        if pd.notna(range_atr) and range_atr >= EXTREME_JUMP_ATR_MULT:
            return False, f"M15 extreme jump spike ({range_atr:.2f}x ATR)", 0
        return True, "M15 regime clear", 5

    @staticmethod
    def evaluate_m5_post_jump(df_m5, direction):
        if len(df_m5) < 5:
            return True, "Insufficient M5 history for jump check", 0
        c = df_m5.iloc[-1]
        p = df_m5.iloc[-2]
        p2 = df_m5.iloc[-3]
        c_range_atr = c.get('range_atr', 0.0)
        p_range_atr = p.get('range_atr', 0.0)
        p2_range_atr = p2.get('range_atr', 0.0)

        if pd.notna(c_range_atr) and c_range_atr >= EXTREME_JUMP_ATR_MULT:
            return False, f"Anti-chase: current M5 jump too large ({c_range_atr:.2f}x ATR)", -10

        recent_jump = (
            (pd.notna(p_range_atr) and p_range_atr >= JUMP_SPIKE_ATR_MULT)
            or (JUMP_COOLDOWN_CANDLES >= 2 and pd.notna(p2_range_atr) and p2_range_atr >= JUMP_SPIKE_ATR_MULT)
        )

        if recent_jump:
            if direction == 'BUY':
                p_bearish_jump = (p['close'] < p['open']) and (p_range_atr >= JUMP_SPIKE_ATR_MULT)
                if p_bearish_jump and c['close'] > c['open'] and c['close'] > p['close']:
                    return True, "Post-jump bullish recovery confirmed", 10
                if (p['close'] > p['open']) and (c['close'] < c['open']) and (p['high'] > p['bb_upper']):
                    return False, "Post-jump exhaustion / reversal risk", -10
                return True, "Post-jump continuation after cooldown", 5
            else:
                p_bullish_jump = (p['close'] > p['open']) and (p_range_atr >= JUMP_SPIKE_ATR_MULT)
                if p_bullish_jump and c['close'] < c['open'] and c['close'] < p['close']:
                    return True, "Post-jump bearish recovery confirmed", 10
                if (p['close'] < p['open']) and (c['close'] > c['open']) and (p['low'] < p['bb_lower']):
                    return False, "Post-jump exhaustion / reversal risk", -10
                return True, "Post-jump continuation after cooldown", 5
        return True, "Normal volatility rhythm", 0


# === M15 Engine ===
class M15Engine:
    @staticmethod
    def find_breakout(df, bias_epoch, bias_direction):
        eligible = df[df['epoch'] >= bias_epoch + TF_H1]
        if eligible.empty:
            return None
        for _, c in eligible.iloc[::-1].iterrows():
            cr = c['high'] - c['low']
            if cr <= 0:
                continue
            body_ratio = abs(c['close'] - c['open']) / cr
            if body_ratio < M15_MIN_BODY:
                continue
            if bias_direction == 'BUY':
                valid = c['close'] > c['ema50'] and c['close'] > c['open']
            else:
                valid = c['close'] < c['ema50'] and c['close'] < c['open']
            if valid:
                return int(c['epoch'])
        return None

    @staticmethod
    def reentry_confirmed(candle, direction):
        zone_low = min(candle['ema50'], candle['bb_mid'])
        zone_high = max(candle['ema50'], candle['bb_mid'])
        touched = candle['low'] <= zone_high and candle['high'] >= zone_low
        if not touched:
            return False
        if direction == 'BUY':
            return candle['close'] > candle['open'] and candle['close'] >= zone_low
        return candle['close'] < candle['open'] and candle['close'] <= zone_high


# === M5 Engine ===
class M5Engine:
    @staticmethod
    def execute(df, direction):
        if len(df) < 25:
            return False, 'Insufficient M5 candles'
        c = df.iloc[-1]
        p = df.iloc[-2]
        required_cols = ['ma5_high', 'ma10_high', 'bb_upper', 'ma5_low', 'ma10_low', 'bb_lower']
        if any(pd.isna(c[col]) for col in required_cols):
            return False, 'M5 indicators warming up'
        cr = c['high'] - c['low']
        if cr <= 0:
            return False, 'Invalid candle range'
        body_ratio = abs(c['close'] - c['open']) / cr
        if body_ratio < M5_MIN_BODY:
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


# === TDI Filter ===
class TDIFilter:
    @staticmethod
    def evaluate(df, direction):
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


# === Quality Score (same as V7.1, but accepts jump_points) ===
class QualityEngine:
    @staticmethod
    def score(h1_df, m15_df, m5_df, direction, tdi_points, jump_points):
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
        score += tdi_points
        score += jump_points
        return min(score, 100)


# === Risk Manager (V7.2: tighter SL/TP) ===
class RiskManager:
    @staticmethod
    def calculate(df, direction):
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


# === Backtest ===
def run_v72_backtest(df_h1_raw, df_m15_raw, df_m5_raw, q_threshold=80, use_jump=True, skip_reentry=False):
    df_h1 = enrich(df_h1_raw)
    df_m15 = enrich(df_m15_raw)
    df_m5 = enrich(df_m5_raw)

    price_map = {}
    for _, row in df_m5.iterrows():
        price_map[int(row['epoch'])] = row

    trades = []

    for i in range(len(df_m5)):
        m5_epoch = int(df_m5.iloc[i]['epoch'])
        h1_idx = df_h1[df_h1['epoch'] <= m5_epoch]
        m15_idx = df_m15[df_m15['epoch'] <= m5_epoch]
        if len(h1_idx) < 60 or len(m15_idx) < 60:
            continue

        h1_hist = h1_idx
        m15_hist = m15_idx.iloc[-40:]
        m5_hist = df_m5.iloc[:i+1]

        # H1 direction
        bias = None
        start = max(1, len(h1_hist) - H1_LOOKBACK)
        for j in range(len(h1_hist) - 1, start - 1, -1):
            c = H1Direction.detect_breakout(h1_hist.iloc[:j+1])
            if c:
                if not H1Direction.invalidated(h1_hist, c[0]):
                    bias = c
                break
        if not bias:
            continue
        direction, bias_epoch, anchor = bias

        # M15 breakout
        m15_full = df_m15[df_m15['epoch'] >= bias_epoch + TF_H1]
        if len(m15_full) == 0:
            continue
        breakout = M15Engine.find_breakout(m15_full, bias_epoch, direction)
        if not breakout:
            continue

        # M15 reentry
        if skip_reentry:
            reentry_epoch = breakout
        else:
            m15_after = df_m15[df_m15['epoch'] >= breakout]
            if len(m15_after) > M15_REENTRY_TIMEOUT:
                continue
            reentry_epoch = None
            for _, hc in m15_after.iterrows():
                if M15Engine.reentry_confirmed(hc, direction):
                    reentry_epoch = int(hc['epoch'])
                    break
            if reentry_epoch is None:
                continue

        # JumpRegimeFilter: M15 regime check
        if use_jump:
            regime_ok, regime_reason, regime_pts = JumpRegimeFilter.check_m15_regime(m15_hist)
            if not regime_ok:
                continue
        else:
            regime_pts = 0

        # M5 execution
        m5_after = m5_hist[m5_hist['epoch'] >= reentry_epoch]
        if len(m5_after) > M5_EXECUTION_TIMEOUT:
            continue

        valid, reason = M5Engine.execute(m5_hist, direction)
        if not valid:
            continue

        # JumpRegimeFilter: M5 post-jump check
        if use_jump:
            jump_ok, jump_reason, jump_pts = JumpRegimeFilter.evaluate_m5_post_jump(m5_hist.iloc[-25:], direction)
            if not jump_ok:
                continue
        else:
            jump_pts = 0

        # TDI
        tdi_ok, tdi_reason, tdi_points = TDIFilter.evaluate(m15_hist, direction)
        if not tdi_ok:
            continue

        # Quality
        quality = QualityEngine.score(h1_hist, m15_hist, m5_hist.iloc[-25:],
                                      direction, tdi_points, regime_pts + jump_pts)
        if quality < q_threshold:
            continue

        # Risk
        risk = RiskManager.calculate(m5_hist.iloc[-25:], direction)
        if risk is None:
            continue

        trades.append({
            'entry': risk['entry'],
            'sl': risk['sl'],
            'tp': risk['tp'],
            'direction': direction,
            'epoch': m5_epoch,
            'quality': quality,
        })

    # Resolve
    for t in trades:
        ep = t['epoch']
        d = t['direction']
        sl = t['sl']
        tp = t['tp']
        found = False
        for j in range(ep, ep + TF_H1 * 6, TF_M5):
            if j not in price_map:
                continue
            row = price_map[j]
            low = float(row['low'])
            high = float(row['high'])
            if d == 'BUY':
                if low <= sl:
                    t['result'] = 'SL'
                    t['pnl_pct'] = -(t['entry'] - sl) / t['entry'] * 100
                    found = True
                    break
                elif high >= tp:
                    t['result'] = 'TP'
                    t['pnl_pct'] = (tp - t['entry']) / t['entry'] * 100
                    found = True
                    break
            else:
                if high >= sl:
                    t['result'] = 'SL'
                    t['pnl_pct'] = -(sl - t['entry']) / t['entry'] * 100
                    found = True
                    break
                elif low <= tp:
                    t['result'] = 'TP'
                    t['pnl_pct'] = (t['entry'] - tp) / t['entry'] * 100
                    found = True
                    break
        if not found:
            t['result'] = 'EXPIRED'
            t['pnl_pct'] = 0.0

    for t in trades:
        t['pnl_pct'] -= COST_PCT

    total = len(trades)
    if total == 0:
        label = f'Q>={q_threshold} jump={use_jump} skip_reentry={skip_reentry}'
        print(f'  {label}: 0 trades')
        return
    wins = sum(1 for t in trades if t['result'] == 'TP')
    gw = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gl = sum(-t['pnl_pct'] for t in trades if t['pnl_pct'] < 0)
    pf = gw / gl if gl > 0 else 0
    exp = sum(t['pnl_pct'] for t in trades) / total
    label = f'Q>={q_threshold} jump={use_jump} skip_reentry={skip_reentry}'
    print(f'  {label}: trades={total:3d} win={wins/total*100:5.1f}% exp={exp:+.3f}% PF={pf:.2f}')


if __name__ == '__main__':
    print('Fetching JD10 candles from Deriv...')
    h1 = fetch_jd10_candles(TF_H1, 2000)
    m15 = fetch_jd10_candles(TF_M15, 2000)
    m5 = fetch_jd10_candles(TF_M5, 2000)
    print(f'H1: {len(h1)}  M15: {len(m15)}  M5: {len(m5)}')

    # Diagnostics
    m15_e = enrich(m15)
    m5_e = enrich(m5)
    squeeze = sum(1 for _, r in m15_e.iterrows() if pd.notna(r.get('bb_width_atr', np.nan)) and r['bb_width_atr'] < M15_SQUEEZE_MAX_WIDTH_ATR)
    extreme_jumps = sum(1 for _, r in m5_e.iterrows() if pd.notna(r.get('range_atr', np.nan)) and r['range_atr'] >= EXTREME_JUMP_ATR_MULT)
    spike_jumps = sum(1 for _, r in m5_e.iterrows() if pd.notna(r.get('range_atr', np.nan)) and JUMP_SPIKE_ATR_MULT <= r['range_atr'] < EXTREME_JUMP_ATR_MULT)
    print(f'M15 squeezes: {squeeze} ({squeeze/len(m15_e)*100:.0f}%)')
    print(f'M5 extreme jumps: {extreme_jumps} ({extreme_jumps/len(m5_e)*100:.0f}%)')
    print(f'M5 spike jumps: {spike_jumps} ({spike_jumps/len(m5_e)*100:.0f}%)')
    print()

    print('=== V7.2 JD10 backtest ===')
    print('-- With jump filter, skip reentry --')
    for qt in [80, 75, 70, 60, 50]:
        run_v72_backtest(h1, m15, m5, q_threshold=qt, use_jump=True, skip_reentry=True)
    print()
    print('-- With jump filter, with reentry --')
    for qt in [80, 75, 70, 60, 50]:
        run_v72_backtest(h1, m15, m5, q_threshold=qt, use_jump=True, skip_reentry=False)
    print()
    print('-- Without jump filter (V7.1 baseline), skip reentry --')
    for qt in [80, 75, 70, 60, 50]:
        run_v72_backtest(h1, m15, m5, q_threshold=qt, use_jump=False, skip_reentry=True)

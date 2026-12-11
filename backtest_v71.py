#!/usr/bin/env python3
"""
Backtest for XAUUSD V7.1 strategy (user's mom's bot).
Replicates: H4 direction -> H1 breakout/reentry -> M15 BBMA execution -> TDI filter -> quality score -> ATR risk.

Data: Yahoo GC=F 5m candles, aggregated into M15/H1/H4.
"""
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone

# === Config (from V7.1) ===
TF_H4 = 14400
TF_H1 = 3600
TF_M15 = 900

H4_MIN_BODY = 0.55
H4_MIN_CLOSE_POSITION = 0.65
H4_LOOKBACK = 24

H1_MIN_BODY = 0.45
H1_REENTRY_TIMEOUT = 6

M15_MIN_BODY = 0.35
M15_CLOSE_POSITION = 0.60
M15_EXECUTION_TIMEOUT = 8

BB_PERIOD = 20
BB_STD = 2
TDI_RSI = 13
TDI_GREEN = 2
TDI_RED = 7
TDI_YELLOW = 34
ATR_PERIOD = 14
SL_BUFFER_ATR = 0.15
MIN_SL_ATR = 1.50
MAX_SL_ATR = 2.50
TP_RR = 2.00
SWING_LOOKBACK = 10

MIN_SETUP_QUALITY = 75
COST_PCT = 0.05  # per trade round trip


# === Data fetch ===
def fetch_gold_5m(months=1):
    hdr = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    url = 'https://query1.finance.yahoo.com/v8/finance/chart/GC=F'
    params = {'range': f'{months}mo', 'interval': '5m'}
    r = requests.get(url, params=params, headers=hdr, timeout=20)
    j = r.json()
    res = j['chart']['result'][0]
    ts = res['timestamp']
    q = res['indicators']['quote'][0]
    df = pd.DataFrame({
        'epoch': ts,
        'open': q['open'],
        'high': q['high'],
        'low': q['low'],
        'close': q['close'],
    })
    df = df.dropna().reset_index(drop=True)
    return df


# === Aggregate 5m into larger timeframes ===
def aggregate(df_5m, multiplier, target_tf):
    """Group 5m candles into target_tf candles."""
    df = df_5m.copy()
    df['bucket'] = df['epoch'] // target_tf
    agg = df.groupby('bucket').agg(
        epoch=('epoch', 'first'),
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
    ).reset_index()
    # epoch should be the start of the bucket
    agg['epoch'] = agg['epoch']
    return agg


# === Indicators (from V7.1 IndicatorEngine) ===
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

    df['rsi'] = calculate_rsi(df['close'], TDI_RSI)
    df['tdi_green'] = df['rsi'].rolling(TDI_GREEN).mean()
    df['tdi_red'] = df['rsi'].rolling(TDI_RED).mean()
    df['tdi_yellow'] = df['rsi'].rolling(TDI_YELLOW).mean()
    return df


# === H4 Direction ===
class H4Direction:
    @staticmethod
    def detect_breakout(df):
        if len(df) < 60:
            return None
        c = df.iloc[-1]
        p = df.iloc[-2]
        candle_range = c['high'] - c['low']
        if candle_range <= 0:
            return None
        body_ratio = abs(c['close'] - c['open']) / candle_range
        buy_close_position = (c['close'] - c['low']) / candle_range
        sell_close_position = (c['high'] - c['close']) / candle_range
        if body_ratio < H4_MIN_BODY:
            return None
        bullish_break = (
            c['close'] > c['open']
            and ((p['close'] <= p['ema50'] and c['close'] > c['ema50'])
                 or (p['close'] <= p['bb_mid'] and c['close'] > c['bb_mid']))
            and c['close'] > c['ema50']
            and c['close'] > c['bb_mid']
            and buy_close_position >= H4_MIN_CLOSE_POSITION
        )
        bearish_break = (
            c['close'] < c['open']
            and ((p['close'] >= p['ema50'] and c['close'] < c['ema50'])
                 or (p['close'] >= p['bb_mid'] and c['close'] < c['bb_mid']))
            and c['close'] < c['ema50']
            and c['close'] < c['bb_mid']
            and sell_close_position >= H4_MIN_CLOSE_POSITION
        )
        if bullish_break:
            return ('BUY', int(c['epoch']), float(c['close']))
        if bearish_break:
            return ('SELL', int(c['epoch']), float(c['close']))
        return None

    @staticmethod
    def invalidated(df, direction):
        c = df.iloc[-1]
        if direction == 'BUY':
            return c['close'] < c['ema50'] and c['close'] < c['bb_mid']
        return c['close'] > c['ema50'] and c['close'] > c['bb_mid']


# === H1 Engine ===
class H1Engine:
    @staticmethod
    def find_breakout(df, bias_epoch, bias_direction):
        eligible = df[df['epoch'] >= bias_epoch + TF_H4]
        if eligible.empty:
            return None
        for _, c in eligible.iloc[::-1].iterrows():
            cr = c['high'] - c['low']
            if cr <= 0:
                continue
            body_ratio = abs(c['close'] - c['open']) / cr
            if body_ratio < H1_MIN_BODY:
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


# === M15 Engine ===
class M15Engine:
    @staticmethod
    def execute(df, direction):
        if len(df) < 25:
            return False, 'Insufficient M15 candles'
        c = df.iloc[-1]
        p = df.iloc[-2]
        required_cols = ['ma5_high', 'ma10_high', 'bb_upper', 'ma5_low', 'ma10_low', 'bb_lower']
        if any(pd.isna(c[col]) for col in required_cols):
            return False, 'M15 indicators warming up'
        candle_range = c['high'] - c['low']
        if candle_range <= 0:
            return False, 'Invalid candle range'
        body_ratio = abs(c['close'] - c['open']) / candle_range
        if body_ratio < M15_MIN_BODY:
            return False, 'Weak M15 candle'
        if direction == 'BUY':
            if c['ma5_high'] > c['bb_upper']:
                return False, 'BBMA Extreme Top BB detected'
            close_position = (c['close'] - c['low']) / candle_range
            valid = (c['close'] > c['open']
                     and c['close'] > c['ma5_high']
                     and c['close'] > c['ma10_high']
                     and close_position >= M15_CLOSE_POSITION
                     and p['close'] <= p['ma5_high'])
        else:
            if c['ma5_low'] < c['bb_lower']:
                return False, 'BBMA Extreme Bottom BB detected'
            close_position = (c['high'] - c['close']) / candle_range
            valid = (c['close'] < c['open']
                     and c['close'] < c['ma5_low']
                     and c['close'] < c['ma10_low']
                     and close_position >= M15_CLOSE_POSITION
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


# === Quality Score ===
class QualityEngine:
    @staticmethod
    def score(h4_df, h1_df, m15_df, direction, tdi_points):
        score = 0
        h = h4_df.iloc[-1]
        m = h1_df.iloc[-1]
        e = m15_df.iloc[-1]
        candle_range = e['high'] - e['low']
        m15_body_ratio = abs(e['close'] - e['open']) / candle_range if candle_range > 0 else 0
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
        if m15_body_ratio >= 0.50:
            score += 10
        elif m15_body_ratio >= M15_MIN_BODY:
            score += 5
        score += 15
        score += tdi_points
        return min(score, 100)


# === Risk Manager ===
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
            raw_distance = entry - (swing - SL_BUFFER_ATR * atr)
        else:
            swing = float(recent['high'].max())
            raw_distance = (swing + SL_BUFFER_ATR * atr) - entry
        distance = min(max(raw_distance, MIN_SL_ATR * atr), MAX_SL_ATR * atr)
        if direction == 'BUY':
            sl = entry - distance
            tp = entry + distance * TP_RR
        else:
            sl = entry + distance
            tp = entry - distance * TP_RR
        return {'entry': entry, 'sl': float(sl), 'tp': float(tp), 'rr': TP_RR, 'atr': atr}


# === Backtest ===
def run_v71_backtest(df_5m):
    # Aggregate into timeframes
    df_h4 = aggregate(df_5m, 1, TF_H4)
    df_h1 = aggregate(df_5m, 1, TF_H1)
    df_m15 = aggregate(df_5m, 1, TF_M15)

    # Enrich all
    df_h4 = enrich(df_h4)
    df_h1 = enrich(df_h1)
    df_m15 = enrich(df_m15)

    # Build a price lookup from 5m for SL/TP resolution
    price_map = {}
    for _, row in df_5m.iterrows():
        price_map[int(row['epoch'])] = row

    trades = []
    bias = None
    setup = None
    h4_idx = 0

    # Iterate through M15 candles
    for i in range(len(df_m15)):
        m15_row = df_m15.iloc[i]
        m15_epoch = int(m15_row['epoch'])
        m15_close = float(m15_row['close'])

        # Get current H1 and H4 (last closed)
        h1_idx = df_h1[df_h1['epoch'] <= m15_epoch]
        h4_idx = df_h4[df_h4['epoch'] <= m15_epoch]

        if len(h1_idx) < 60 or len(h4_idx) < 60:
            continue

        h1_df = h1_idx.iloc[-1:].copy()
        h4_df = h4_idx.iloc[-1:].copy()
        # For TDI and quality we need more history
        h1_hist = h1_idx.iloc[-40:]
        h4_hist = h4_idx.iloc[-24:]
        m15_hist = df_m15.iloc[:i+1].iloc[-25:]

        # === H4 direction ===
        if bias is None or setup is None:
            bias = H4Direction.detect_breakout(h4_hist)
            if bias:
                setup = {
                    'direction': bias[0],
                    'bias_epoch': bias[1],
                    'stage': 'WAIT_H1_BREAK',
                    'breakout_epoch': 0,
                    'reentry_epoch': 0,
                }
            else:
                continue
        else:
            # Check invalidation
            if H4Direction.invalidated(h4_hist, setup['direction']):
                bias = None
                setup = None
                continue

        # === H1 breakout ===
        if setup and setup['stage'] == 'WAIT_H1_BREAK':
            h1_full = df_h1[df_h1['epoch'] >= setup['bias_epoch'] + TF_H4]
            if len(h1_full) == 0:
                continue
            breakout = H1Engine.find_breakout(h1_full, setup['bias_epoch'], setup['direction'])
            if breakout:
                setup['breakout_epoch'] = breakout
                setup['stage'] = 'WAIT_H1_REENTRY'
            continue

        if setup and setup['stage'] == 'WAIT_H1_REENTRY':
            h1_after = df_h1[df_h1['epoch'] >= setup['breakout_epoch']]
            if len(h1_after) > H1_REENTRY_TIMEOUT:
                bias = None
                setup = None
                continue
            if H1Engine.reentry_confirmed(h1_df.iloc[0], setup['direction']):
                setup['reentry_epoch'] = m15_epoch
                setup['stage'] = 'WAIT_M15_EXECUTION'
            continue

        if setup and setup['stage'] == 'WAIT_M15_EXECUTION':
            m15_after = df_m15[df_m15['epoch'] >= setup['reentry_epoch']]
            if len(m15_after) > M15_EXECUTION_TIMEOUT:
                bias = None
                setup = None
                continue

            valid, reason = M15Engine.execute(m15_hist, setup['direction'])
            if not valid:
                continue

            tdi_ok, tdi_reason, tdi_points = TDIFilter.evaluate(h1_hist, setup['direction'])
            if not tdi_ok:
                continue

            quality = QualityEngine.score(h4_hist, h1_hist, m15_hist, setup['direction'], tdi_points)
            if quality < MIN_SETUP_QUALITY:
                continue

            risk = RiskManager.calculate(m15_hist, setup['direction'])
            if risk is None:
                continue

            # === OPEN TRADE ===
            trade = {
                'entry': risk['entry'],
                'sl': risk['sl'],
                'tp': risk['tp'],
                'direction': setup['direction'],
                'epoch': m15_epoch,
                'quality': quality,
                'resolved': False,
            }
            trades.append(trade)

            # Reset setup - no new signals while trade is open
            bias = None
            setup = None
            break  # one trade per setup, stop iterating

    # === Resolve trades using 5m data ===
    for t in trades:
        # Search forward from entry for SL/TP hit
        entry_epoch = t['epoch']
        direction = t['direction']
        sl = t['sl']
        tp = t['tp']

        found = False
        # Search next 100 5m candles (~8 hours)
        for j in range(entry_epoch, entry_epoch + TF_H1 * 10, 300):
            if j not in price_map:
                continue
            row = price_map[j]
            low = float(row['low'])
            high = float(row['high'])

            if direction == 'BUY':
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

    # Stats
    total = len(trades)
    if total == 0:
        print('No trades generated.')
        return

    wins = sum(1 for t in trades if t['result'] == 'TP')
    losses = total - wins
    win_rate = wins / total * 100

    gross_win = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gross_loss = sum(-t['pnl_pct'] for t in trades if t['pnl_pct'] < 0)

    # Apply costs
    for t in trades:
        t['pnl_pct'] -= COST_PCT

    gross_win_net = sum(t['pnl_pct'] for t in trades if t['pnl_pct'] > 0)
    gross_loss_net = sum(-t['pnl_pct'] for t in trades if t['pnl_pct'] < 0)

    pf = gross_win_net / gross_loss_net if gross_loss_net > 0 else 0
    expectancy = (sum(t['pnl_pct'] for t in trades) / total)

    print(f'=== V7.1 Strategy Backtest ===')
    print(f'Trades:     {total}')
    print(f'Wins/Losses: {wins} / {losses}')
    print(f'Win rate:   {win_rate:.1f}%')
    print(f'Gross win:  {gross_win:.3f}%  Gross loss: {gross_loss:.3f}%')
    print(f'Cost applied: {COST_PCT}% per trade')
    print(f'Expectancy: {expectancy:+.3f}%')
    print(f'Profit factor: {pf:.2f}')
    print()

    # Per-trade breakdown
    print('Per-trade results:')
    for t in trades:
        print(f'  {t["direction"]:4s} q={t["quality"]:3d} entry={t["entry"]:.1f} sl={t["sl"]:.1f} tp={t["tp"]:.1f} -> {t["result"]:7s} pnl={t["pnl_pct"]:+.3f}%')


if __name__ == '__main__':
    print('Fetching 1mo 5m gold data...')
    df = fetch_gold_5m(1)
    print(f'Got {len(df)} 5m candles')
    print(f'Period: {datetime.fromtimestamp(df["epoch"].iloc[0], timezone.utc)} to {datetime.fromtimestamp(df["epoch"].iloc[-1], timezone.utc)}')
    print()
    run_v71_backtest(df)

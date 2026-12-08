# Gold + JD10 Telegram Signal Bot

Telegram bot that monitors **Gold (XAU/USD)** and **Deriv JD10 (Jump 10 Index)**,
generates confidence-scored signals, and pushes them **to a Telegram group** in
friendly **Indonesian (with English toggle)**, including auto-generated charts.

## Features

- 📡 **Live data**:
  - **JD10** → Deriv Options API public feed: `wss://api.derivws.com/trading/v1/options/ws/public` (WebSocket, no auth, auto-reconnecting)
  - **Gold (XAU/USD)** → Yahoo Finance `GC=F` (COMEX gold futures) polled every 15s, with 5-day historical warm-up on startup
  - ⚠️ The legacy `ws.derivws.com` endpoint was retired by Deriv (returns HTTP 520) — this bot uses the current endpoint
- 🧠 **Signal engines**:
  - Gold: EMA alignment, RSI, MACD, Bollinger Bands, support/resistance, regime gate
  - JD10: tick momentum z-scores, drift, jump detection, jump-recency decay, quiet-risk
- 🤝 **Ensemble**: confidence-weighted, gated by `MIN_SIGNAL_CONFIDENCE`, deduped with cooldown
- 📨 **Group push**: every new signal is pushed to `GROUP_CHAT_ID` as a **styled signal card** — colored confidence pill, price, indicator breakdown (RSI/EMA/regime/jumps/key levels), risk note, plus a dark-themed chart with candles, EMAs, support/resistance and a signal marker
- 💹 **Rich `/price`**: price summary with 24h change (green/red, arrow, period label)
- 📈 **Styled `/stats`**: win-rate bar, wins/losses, average confidence per asset
- 🔔 **Price alerts**: `/alert gold 3250` — fires when price crosses the target
- 📊 **Real accuracy tracking**: every pushed signal is logged and auto-resolved (win/loss) → `/stats`
- 🗣 **Bilingual**: `/lang id|en`
- 🧪 **Demo mode**: simulated market data (3h of history) so you can test the whole bot without a live feed

## Setup

```bash
cd gold-jd10-telegram-bot
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```ini
TELEGRAM_BOT_TOKEN=<your bot token from BotFather>
GROUP_CHAT_ID=-100xxxxxxxxxxxxx   # the group that receives signals
DEMO_MODE=1                       # set to 0 for LIVE data (JD10 via Deriv + gold via Yahoo)
MIN_SIGNAL_CONFIDENCE=60
DEFAULT_LANG=id
```

## Run

```bash
# Demo mode first (safe test):
python3 main.py

# Live mode (VPS or local, needs internet to Deriv + Yahoo):
DEMO_MODE=0 python3 main.py
```

In demo mode the bot starts instantly with simulated history — try `/price`,
`/signal`, `/chart gold`, `/alert jd10 1005`, `/stats`.

## Commands

| Command | Purpose |
|---|---|
| `/start` | Welcome |
| `/gold`, `/jd10`, `/chart gold` | Price + chart for an asset |
| `/price` | Both assets' latest prices |
| `/signal` | Current best signals (on-demand, ignores cooldown) |
| `/alert <asset> <price>` | Price alert, e.g. `/alert gold 3250` |
| `/stats` | Real signal accuracy (win rate, resolved count) |
| `/backtest` | Run backtest on historical data and show honest metrics |
| `/lang id|en` | Switch language |
| `/help` | Command list |

## Notes & Honest Limits

- **JD10 is monitor-only by default.** It's a cryptographically random synthetic
  index — backtest-proven: no parameter combination produces a directional edge
  (all configs lose after costs). The bot still monitors JD10 (price, jumps,
  momentum, alerts, charts) and shows analysis on demand via `/jd10` and
  `/signal`, but does **not** auto-push JD10 BUY/SELL signals to the group.
  Re-enable pushes with `JD10_PUSH_SIGNALS=1` in `.env` if you want them.
- **Gold** is backtest-tuned (ADX trend filter + stop-loss/take-profit) and
  shows a modest positive expectancy — but it's research, not a guarantee.
- `/stats` shows the bot's **actual** resolved record — trust that, not claims.
- Live Deriv data requires outbound WebSocket access (works on VPS/local
  machines; this sandbox blocks it, so live verification must happen on your
  deployment host).
- The bot analyzes and notifies; it does **not** place trades automatically.

## Backtest

Run the signal engines over historical data to see honest performance metrics
(win rate, expectancy, profit factor, average confidence) — the same resolution
rule as live signals.

```bash
# Standalone (fetches fresh history: 5d gold + 2000 JD10 ticks)
python3 backtest.py
python3 backtest.py --gold-days 10 --eval-every 30 --resolve-steps 10

# Or in the bot: /backtest  (uses stored history, fetches fresh if too short)
```

The report is saved to `backtest_report.txt`. No transaction costs are modeled,
so real results may be lower — treat it as research, not a promise.

## Tests

```bash
python3 tests/test_pipeline.py   # demo-mode end-to-end pipeline test
```

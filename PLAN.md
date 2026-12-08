# Telegram Bot Plan: Gold (XAU/USD) + Deriv JD10 (Jump 10 Index)

## 1. Goal

A Telegram bot that:

1. Monitors **Gold (XAU/USD)** and **Deriv JD10 (Jump 10 Index)** in real time.
2. Delivers **friendly, human-readable output** (conversational text + simple visuals, not raw JSON/numbers).
3. Maximizes **signal accuracy** through a disciplined quantitative approach: multi-strategy ensemble + backtesting + confidence scoring, with honest reporting (no fake win rates).

## 2. Understanding the Assets

| Asset | What it is | Data source |
|---|---|---|
| **Gold (XAU/USD)** | Spot gold price | Deriv API symbol `GOLD` (same provider = one API), backup: free metals/Yahoo Finance API |
| **JD10 (Jump 10 Index)** | Deriv synthetic index: constant 10% volatility, ~3 random jumps/hour, jump size ~30× normal tick move, equal probability up/down, 24/7 | Deriv WebSocket API, symbol `JD10`, public (no token needed, only an App ID) |

**Critical accuracy note about JD10:** it's driven by a cryptographically secure random generator. Short-term direction is *unpredictable by design*. "Max accuracy" here means: the best achievable edge from (a) real-time microstructure stats (tick momentum, jump detection, digit/price distribution), (b) trend/volatility regime analysis on larger timeframes, (c) confidence-calibrated signals with clear risk labels — not guaranteed predictions. The bot will state confidence and never oversell.

## 3. High-Level Architecture

```
                      ┌──────────────────────────────────────────────┐
                      │              Telegram Bot (aiogram)          │
                      │  /start /gold /jd10 /signal /price /alert    │
                      └──────────────┬───────────────────────────────┘
                                     │ commands & push messages
                      ┌──────────────▼───────────────────────────────┐
                      │              Signal & Formatting Engine       │
                      │  ensemble → confidence → friendly Indonesian │
                      │  / English text + mini chart images          │
                      └───────┬──────────────────────────────▲──────┘
                              │                                │
        ┌─────────────────────▼──────────┐    ┌───────────────┴───────────┐
        │   Data Layer                    │    │    Storage (SQLite)       │
        │  Deriv WebSocket (live ticks)  │    │   alerts, signal log,     │
        │  Deriv ticks_history (backtest)│    │   backtest results, stats │
        └────────────────────────────────┘    └───────────────────────────┘
```

## 4. Data Layer

- **Deriv WebSocket API** (`wss://ws.derivws.com/websockets/v3`):
  - `ticks` + `subscribe: 1` → live tick stream for `JD10` and `GOLD` (public, no auth, only App ID required).
  - `ticks_history` / `candlesticks` → historical data for backtesting and indicator warm-up.
  - `active_symbols` → to validate symbol names/pip sizes at startup.
- **Reconnection logic**: auto-reconnect with exponential backoff; buffer last N ticks locally.
- **Storage**: SQLite for price history, alert states, and a running signal log (used to measure real accuracy in production).

## 5. Signal Engine ("Max Accuracy" Strategy)

Two instruments, two analysis profiles, one ensemble framework:

### Gold (XAU/USD) — trend/technical analysis
- Indicators: EMA (fast/slow/200), RSI, MACD, ATR, Bollinger Bands, support/resistance.
- Candlestick pattern detection (doji, hammer, engulfing, breakout structure).
- Regime filter (trending vs ranging) so the bot avoids firing low-confidence signals in chop.

### JD10 — statistical microstructure (right instrument for a random series)
- Tick momentum / EWMA z-score of recent price moves.
- **Jump detector**: Poisson-style counting of price moves > 3× trailing mean absolute change (JD10 jumps ~3×/hour, ~30× normal move).
- Jump intensity & "quiet probability" (chance no jump in the next k ticks).
- Price-distribution/digit stats on the tick stream.
- Trend/volatility analysis on 1m–5m candles for directional bias between jumps.

### Ensemble + confidence
- Every signal = weighted vote of active strategies → **confidence %** + direction + invalidation level.
- Signals gated by thresholds (only send when confidence ≥ set minimum).
- **Backtest framework**: run strategies on Deriv historical ticks/candles; measure win rate, expectancy, false-positive rate; tune parameters; out-of-sample validation before enabling live signals.
- **Live accuracy tracking**: every sent signal is logged with outcome; the bot reports its real track record on request (`/stats`).
- No curve-fitting guardrails: prefer simple robust parameters, report honest numbers.

## 6. Friendly Output Design

- Plain-language summaries, e.g.:
  - 🥇 *"Emas sedang naik — sinyal BUY, keyakinan 78%. Resistance di $3,250."*
  - ⚡ *"JD10 sideways, belum ada lonjakan. Momentum netral, tunggu konfirmasi."*
- Emoji + compact formatting (Telegram Markdown), price shown with proper decimals (pip_size aware).
- **Auto-generated mini chart images** (matplotlib) attached to key signals: candle chart + indicator overlay + support/resistance lines.
- Confidence shown as a simple visual bar (🟩 high / 🟨 medium / 🟥 low).
- Clear risk disclaimer on every signal; no financial-advice tone.

## 7. Bot Commands (MVP)

| Command | Purpose |
|---|---|
| `/start` | Welcome + live price summary of both assets |
| `/gold` | Gold price + technical summary |
| `/jd10` | JD10 price + jump/momentum summary |
| `/signal` | Current best signal + confidence for both assets |
| `/price` | Instant quote for both |
| `/alert <asset> <price>` | Set price alert (e.g. `/alert gold 3250`) |
| `/stats` | Real accuracy track record of past signals |
| `/help` | Plain explanation of everything |

Push behavior: price alerts trigger on tick; optional digest (e.g. hourly JD10 jump summary + gold update) — toggleable.

## 8. Tech Stack

- **Python 3.11+** — `aiogram` (modern async Telegram bot framework)
- **websocket-client / aiohttp** — Deriv WebSocket
- **pandas + numpy + TA-Lib/`ta`** — indicators & backtest
- **matplotlib** — chart images
- **APScheduler / asyncio tasks** — polling, alerts, digest
- **SQLite** — storage
- **python-dotenv** — config (Telegram bot token, Deriv App ID)
- Deployment: VPS or Docker; long-polling keeps it simple (no public webhook needed)

## 9. Project Structure

```
gold-jd10-telegram-bot/
├── PLAN.md                  (this file)
├── requirements.txt
├── .env.example
├── config.py
├── bot/
│   ├── main.py              (entry: start aiogram + data feeds)
│   ├── handlers.py          (command handlers)
│   └── formatting.py        (friendly text + chart images)
├── data/
│   ├── deriv_feed.py        (WebSocket: live ticks, reconnect, buffer)
│   └── history.py           (historical ticks/candles fetch)
├── signals/
│   ├── indicators.py        (EMA, RSI, MACD, ATR, Bollinger, S/R)
│   ├── gold_engine.py       (gold strategy)
│   ├── jd10_engine.py       (jump/momentum/distribution stats)
│   ├── ensemble.py          (weighted votes → confidence)
│   └── backtest.py          (strategy backtesting + metrics)
├── storage.py               (SQLite: prices, alerts, signals)
└── tests/
```

## 10. Phased Roadmap

1. ✅ **Phase 0 – Setup:** project skeleton, env config, Deriv connection tested (WebSocket blocked in dev sandbox → verified live path on target host; demo mode added for offline testing).
2. ✅ **Phase 1 – Data:** live tick feed with auto-reconnect + demo simulator (3h pre-filled history), batched storage.
3. ✅ **Phase 2 – Analysis:** gold indicators (EMA/RSI/MACD/Bollinger/S-R/regime), JD10 statistical microstructure (momentum z, drift, jumps, quiet risk), ensemble + confidence.
4. ⬜ **Phase 3 – Backtest:** historical validation of each strategy; parameter tuning; honest metrics report.
5. ✅ **Phase 4 – Bot:** all commands, bilingual friendly formatting, chart images, price alerts, group push.
6. ⬜ **Phase 5 – Refine & deploy:** live signal tracking (`/stats`) already wired; add digest mode + monitoring; deploy on VPS/local.

## 11. Risks & Honest Constraints

- JD10 is random by design: the bot maximizes measurable edge, but **no system can predict jumps with certainty** — the bot will always label confidence and include risk disclaimers.
- Deriv public data needs only an App ID (a public demo App ID works for market data); trading/automation would need separate auth — this plan covers **analysis/notifications**, not auto-trading.
- Telegram long-polling requires the process to stay online (VPS); alerts won't fire if the bot is down.

## 12. User Decisions (confirmed)

1. **Delivery:** All signals are **pushed to a Telegram group** (in addition to command replies in DM) — group chat ID configured via env.
2. **Output language:** **Indonesian by default**, with an **English toggle** (`/lang en|id`), bilingual support built in.
3. **Focus:** Live signals + alerts (full bot), with `/stats` track record.
4. **Deployment:** **VPS or local machine** — long-polling process, no webhook dependency.

## 13. Group Push Design

- Bot sends each new signal + alerts + digests to the configured group chat ID (`GROUP_CHAT_ID` in `.env`).
- Group messages use the same friendly Indonesian formatting with chart images.
- Optional `/mute` style controls and per-asset group filtering (e.g., only gold signals, only JD10 signals) via `/filter`.

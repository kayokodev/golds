"""Central configuration loaded from environment / .env."""
from pathlib import Path

from dotenv import load_dotenv
import os

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
    GROUP_CHAT_ID = os.getenv("GROUP_CHAT_ID", "")

    # Deriv Options API — public market data endpoint (no app_id, no auth needed)
    DERIV_WS_URL = os.getenv(
        "DERIV_WS_URL", "wss://api.derivws.com/trading/v1/options/ws/public"
    )
    DERIV_APP_ID = os.getenv("DERIV_APP_ID", "")  # not required for public market data

    # Gold source: Yahoo Finance (GC=F = COMEX gold futures), polled over HTTPS
    GOLD_YAHOO_SYMBOL = os.getenv("GOLD_YAHOO_SYMBOL", "GC=F")
    GOLD_POLL_INTERVAL_SEC = int(os.getenv("GOLD_POLL_INTERVAL_SEC", "15"))

    DEMO_MODE = os.getenv("DEMO_MODE", "1") == "1"
    MIN_SIGNAL_CONFIDENCE = int(os.getenv("MIN_SIGNAL_CONFIDENCE", "60"))
    # JD10 is a random synthetic index — its confidence is capped lower, so its
    # gate is lower too. Honest signals, not hype.
    JD10_MIN_SIGNAL_CONFIDENCE = int(os.getenv("JD10_MIN_SIGNAL_CONFIDENCE", "45"))
    # Backtest proved JD10 directional signals have no edge (random index).
    # Monitor-only by default: JD10 analysis/context still works, but no
    # directional signals are auto-pushed to the group. Set to "1" to re-enable.
    JD10_PUSH_SIGNALS = os.getenv("JD10_PUSH_SIGNALS", "0") == "1"
    DEFAULT_LANG = os.getenv("DEFAULT_LANG", "id")
    ALERT_CHECK_INTERVAL_SEC = int(os.getenv("ALERT_CHECK_INTERVAL_SEC", "5"))

    # Assets
    GOLD_SYMBOL = "GOLD"
    JD10_SYMBOL = "JD10"
    SYMBOLS = [GOLD_SYMBOL, JD10_SYMBOL]

    # Storage
    DB_PATH = str(BASE_DIR / "bot.db")

    # Signal engine
    TICK_BUFFER = 500        # rolling buffer of recent ticks per symbol
    HISTORY_FETCH = 500      # ticks fetched on startup for warm-up
    CANDLESTICK_INTERVAL = "60"  # 1-minute candles


config = Config()

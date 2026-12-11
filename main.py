"""Entry point: wires the Deriv feed, signal engine, alerts, and Telegram bot."""
import asyncio
import time

from aiogram import Bot, Dispatcher

from bot import handlers
from config import config
from data.deriv_feed import TickFeed
from signals.ensemble import Ensemble
from storage import Storage

storage = Storage(config.DB_PATH)
feed = TickFeed()
ensemble = Ensemble(min_confidence=config.MIN_SIGNAL_CONFIDENCE,
                    jd10_min_confidence=config.JD10_MIN_SIGNAL_CONFIDENCE)

SIGNAL_INTERVAL = 15        # seconds between signal evaluations
SIGNAL_RESOLVE_AFTER = 30 * 60   # resolve a signal 30 min after it fired
# Signal smoothing: require the same direction for N consecutive evaluations
# before pushing, and average confidence over the last N to avoid jumpy numbers.
SIGNAL_CONFIRM_EVALS = 3    # consecutive evaluations needed before sending
CONFIDENCE_SMOOTHING = 3    # number of recent confidences to average
HEARTBEAT_INTERVAL = 2 * 60 * 60   # 2 hours between heartbeat messages

# Track recent signal state per symbol for confirmation + smoothing
_signal_history: dict[str, list[dict]] = {}


_tick_buffer: list = []


def on_tick(symbol, quote, epoch):
    _tick_buffer.append((symbol, epoch, quote))
    handlers._last_ticks[symbol] = feed.history(symbol, config.TICK_BUFFER)
    if len(_tick_buffer) >= 200:
        storage.save_ticks_batch(_tick_buffer)
        _tick_buffer.clear()


feed.on_tick = on_tick


async def signal_loop(bot: Bot):
    """Periodically evaluate the ensemble and push confirmed signals to the group.

    Uses a confirmation period (same direction for N consecutive evaluations)
    and confidence smoothing (average of recent confidences) to reduce the
    stepwise / jumpy behavior of threshold-based signals.
    """
    while True:
        try:
            ticks_by_symbol = {s: feed.history(s, config.TICK_BUFFER) for s in config.SYMBOLS}
            jd10_candles = feed.get_jd10_candles()
            sigs = ensemble.analyze_all(ticks_by_symbol, jd10_candles=jd10_candles)
            targets = [c for c in [config.GROUP_CHAT_ID] if c]
            for sig in sigs:
                # JD10 is monitor-only by default (no directional edge on a
                # random index) — skip auto-pushing its signals to the group.
                # Can be toggled at runtime via /jd10off / /jd10on commands.
                if sig.symbol == config.JD10_SYMBOL and not handlers.handlers_jd10_enabled[0]:
                    continue

                sym = sig.symbol
                # Record this evaluation in the history buffer
                entry = {"direction": sig.direction, "confidence": sig.confidence,
                         "price": sig.price}
                hist = _signal_history.setdefault(sym, [])
                hist.append(entry)
                if len(hist) > CONFIDENCE_SMOOTHING * 2:
                    hist.pop(0)

                # Only push HOLD if we have enough history — no need to send HOLD messages
                if sig.direction == "HOLD":
                    continue

                # Confirmation: check the last N evaluations all agree on direction
                if len(hist) < SIGNAL_CONFIRM_EVALS:
                    continue
                recent = hist[-SIGNAL_CONFIRM_EVALS:]
                if not all(e["direction"] == sig.direction for e in recent):
                    continue

                # Smooth confidence: average of the last CONFIDENCE_SMOOTHING entries
                confs = [e["confidence"] for e in hist[-CONFIDENCE_SMOOTHING:]
                         if e["direction"] != "HOLD"]
                smoothed_conf = (sum(confs) / len(confs)
                                 if confs else sig.confidence)

                # Build a smoothed signal (same data, just smoothed confidence)
                smoothed_sig = type(sig)(
                    sig.symbol, sig.direction,
                    round(smoothed_conf, 1),
                    sig.price, sig.reason, sig.meta,
                )
                await handlers.send_signal_to_groups(bot, storage, feed,
                                                     smoothed_sig, targets)
        except Exception as e:
            print(f"[signal_loop] error: {e}")
        await asyncio.sleep(SIGNAL_INTERVAL)


async def alert_loop(bot: Bot):
    """Check price alerts against the latest quotes."""
    while True:
        try:
            for alert in storage.active_alerts():
                price = feed.latest(alert["symbol"])
                if price and price >= alert["price"]:
                    storage.trigger_alert(alert["id"])
                    lang = handlers.get_lang(alert["chat_id"])
                    text = handlers.alert_message(alert["symbol"], price,
                                                  alert["price"], lang)
                    await bot.send_message(alert["chat_id"], text, parse_mode="HTML")
        except Exception as e:
            print(f"[alert_loop] error: {e}")
        await asyncio.sleep(config.ALERT_CHECK_INTERVAL_SEC)


async def resolve_loop():
    """Resolve past signals against current price to build the real accuracy log."""
    while True:
        try:
            now = time.time()
            conn_rows = _pending_signals(now)
            for row in conn_rows:
                sig_id, symbol, direction, price, _epoch = row
                cur = feed.latest(symbol)
                if cur is None:
                    continue
                if direction == "BUY":
                    outcome = "win" if cur >= price * 1.001 else "loss"
                else:
                    outcome = "win" if cur <= price * 0.999 else "loss"
                storage.resolve_signal(sig_id, outcome, direction)
        except Exception as e:
            print(f"[resolve_loop] error: {e}")
        await asyncio.sleep(60)


def _pending_signals(now: float):
    import sqlite3
    conn = sqlite3.connect(config.DB_PATH)
    rows = conn.execute(
        "SELECT id, symbol, direction, price, epoch FROM signals WHERE resolved=0 AND epoch < ?",
        (now - SIGNAL_RESOLVE_AFTER,),
    ).fetchall()
    conn.close()
    return rows


async def heartbeat_loop(bot: Bot):
    """Send a heartbeat / alive message every 2 hours with current prices."""
    while True:
        try:
            if config.GROUP_CHAT_ID:
                if feed is not None:
                    data = {s: handlers._change_info(storage, feed, s)
                            for s in config.SYMBOLS}
                else:
                    data = {s: {"price": p} for s, p in feed.prices().items()}
                lang = handlers.get_lang(config.GROUP_CHAT_ID)
                text = handlers.heartbeat_message(data, lang, config)
                await bot.send_message(config.GROUP_CHAT_ID, text,
                                       parse_mode="HTML")
                print(f"[heartbeat] sent at {time.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception as e:
            print(f"[heartbeat] error: {e}")
        await asyncio.sleep(HEARTBEAT_INTERVAL)


async def main():
    if not config.TELEGRAM_BOT_TOKEN:
        print("❌ TELEGRAM_BOT_TOKEN belum diisi — salin .env.example ke .env dan isi token bot.")
        return

    feed.start()
    print(f"[main] feed started (demo={config.DEMO_MODE}), waiting for warm-up data...")
    await asyncio.sleep(10)  # warm-up so first /signal has history

    bot = Bot(token=config.TELEGRAM_BOT_TOKEN)
    dp = Dispatcher()
    handlers.register_handlers(dp, storage,
                                get_ticks=lambda s: feed.history(s, config.TICK_BUFFER),
                                get_prices=feed.prices, feed=feed)

    async with bot:
        asyncio.create_task(signal_loop(bot))
        asyncio.create_task(alert_loop(bot))
        asyncio.create_task(resolve_loop())
        asyncio.create_task(heartbeat_loop(bot))
        print("[main] bot polling started — signals will push to group:",
              config.GROUP_CHAT_ID or "(not set)")
        await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

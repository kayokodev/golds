"""Telegram command handlers + signal push logic (rich, styled Indonesian/English)."""
import time

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import BufferedInputFile

from bot.formatting import (alert_message, esc, help_message, heartbeat_message,
                            make_chart_png, name, price_summary, signal_message,
                            stats_message, welcome_message)
from config import config
from signals.backtest import format_report, run_backtest
from signals.gold_engine import GoldEngine
from signals.indicators import Signal
from signals.jd10_engine import JD10Engine
from storage import Storage

# Runtime toggle for JD10 signal pushing (set by /jd10off / /jd10on commands).
# [0] = True means JD10 signals are enabled.
handlers_jd10_enabled = [bool(config.JD10_PUSH_SIGNALS)]

_langs: dict[str, str] = {}
_last_ticks: dict[str, list] = {}


def get_lang(chat_id: str) -> str:
    return _langs.get(chat_id, config.DEFAULT_LANG)


def _change_info(storage: Storage, feed, symbol: str):
    """Compute change vs 24h ago (or earliest available data)."""
    cur = feed.latest(symbol)
    if cur is None:
        return {"price": None, "change": None, "period": ""}
    base = storage.closest_before(symbol, int(time.time()) - 86400)
    period = "24 jam" if base else ""
    if base is None:
        base = storage.oldest_tick(symbol)
        period = "data tersedia" if base else ""
    if base is None:
        return {"price": cur, "change": None, "period": ""}
    base_price = base[1]
    if base_price <= 0:
        return {"price": cur, "change": None, "period": period}
    change = (cur - base_price) / base_price * 100
    return {"price": cur, "change": change, "period": period}


async def send_signal_to_groups(bot: Bot, storage: Storage, feed=None, sig: Signal | None = None,
                                chat_ids: list[str] | None = None):
    """Push a signal (styled text + chart) to the configured group and/or DM chats.

    Compatible with both call styles:
      - new:   send_signal_to_groups(bot, storage, feed, sig, chat_ids)
      - old:   send_signal_to_groups(bot, storage, sig, chat_ids)
    """
    # old-signature compatibility: if `feed` actually holds a Signal, shift args
    if isinstance(feed, Signal):
        sig, chat_ids, feed = feed, sig, None
    if sig is None:
        return

    storage.log_signal(sig.symbol, sig.direction, sig.confidence, sig.price, sig.reason,
                       epoch=time.time(), votes=sig.meta.get("votes") if sig.meta else None)
    text = signal_message(sig, "id")
    png = make_chart_png(sig.symbol, _last_ticks.get(sig.symbol, []), sig)
    for cid in chat_ids:
        if not cid:
            continue
        await bot.send_message(cid, text, parse_mode="HTML")
        if png:
            await bot.send_photo(
                cid, BufferedInputFile(png, filename=f"{sig.symbol}_signal.png"),
                caption=text, parse_mode="HTML",
            )


def register_handlers(dp: Dispatcher, storage: Storage, get_ticks, get_prices, feed=None):
    async def start(message: types.Message):
        lang = get_lang(message.chat.id)
        await message.answer(welcome_message(lang), parse_mode="HTML")

    async def help_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        await message.answer(help_message(lang), parse_mode="HTML")

    async def lang_cmd(message: types.Message):
        lang = (message.text.split()[1] if len(message.text.split()) > 1 else "").lower()
        if lang in ("id", "en"):
            _langs[message.chat.id] = lang
            txt = f"✅ Bahasa diatur ke <b>{'Indonesia' if lang == 'id' else 'English'}</b>"
        else:
            txt = "⚠️ Gunakan /lang id atau /lang en"
        await message.answer(txt, parse_mode="HTML")

    async def price_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        if feed is None:
            data = {s: {"price": p} for s, p in get_prices().items()}
        else:
            data = {s: _change_info(storage, feed, s) for s in config.SYMBOLS}
        await message.answer(price_summary(data, lang), parse_mode="HTML")

    async def asset_cmd(message: types.Message):
        cmd = message.text.split()[0].lower()
        symbol = "GOLD" if "gold" in cmd else "JD10"
        lang = get_lang(message.chat.id)
        ticks = get_ticks(symbol)
        if not ticks:
            await message.answer("⏳ Menunggu data market...")
            return
        if feed is not None:
            data = {symbol: _change_info(storage, feed, symbol)}
        else:
            data = {symbol: {"price": ticks[-1][1]}}
        text = price_summary(data, lang)
        png = make_chart_png(symbol, ticks)
        if png:
            await message.answer_photo(
                BufferedInputFile(png, filename=f"{symbol}_chart.png"),
                caption=text, parse_mode="HTML",
            )
        else:
            await message.answer(text, parse_mode="HTML")

    async def signal_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        from signals.ensemble import Ensemble
        ens = Ensemble(min_confidence=0)
        sigs = ens.analyze_all({s: get_ticks(s) for s in config.SYMBOLS})
        if not sigs:
            await message.answer("⏳ Belum ada sinyal kuat. Coba lagi nanti atau lihat /price.")
            return
        texts = [signal_message(s, lang) for s in sigs]
        await message.answer("\n\n".join(texts), parse_mode="HTML")

    async def alert_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        parts = message.text.split()
        if len(parts) < 3:
            await message.answer("⚠️ Contoh: /alert gold 3250")
            return
        sym = parts[1].upper()
        if sym not in config.SYMBOLS:
            await message.answer("⚠️ Asset harus: gold atau jd10")
            return
        try:
            price = float(parts[2])
        except ValueError:
            await message.answer("⚠️ Harga harus angka. Contoh: /alert gold 3250")
            return
        alert_id = storage.add_alert(sym, message.chat.id, price, "above")
        if lang == "id":
            await message.answer(
                f"✅ <b>Alert diatur</b>\n📊 {esc(name(sym, 'id'))} → target "
                f"<b>{price:,.2f}</b>\n(alert #{alert_id})",
                parse_mode="HTML")
        else:
            await message.answer(
                f"✅ <b>Alert set</b>\n📊 {esc(name(sym, 'en'))} → target "
                f"<b>{price:,.2f}</b>\n(alert #{alert_id})",
                parse_mode="HTML")

    async def stats_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        all_stats = storage.signal_stats()
        gold_stats = storage.signal_stats("GOLD")
        jd_stats = storage.signal_stats("JD10")
        txt = (stats_message(all_stats, lang)
               + "\n\n" + (stats_message(gold_stats, lang) if gold_stats["total"] else "")
               + (("\n" + stats_message(jd_stats, lang)) if jd_stats["total"] else ""))
        # Per-factor attribution breakdown
        gold_factors = storage.factor_accuracy("GOLD")
        if gold_factors:
            from bot.formatting import factor_attribution_message
            txt += "\n\n" + factor_attribution_message(gold_factors, "GOLD", lang)
        await message.answer(txt, parse_mode="HTML")

    async def backtest_cmd(message: types.Message):
        lang = get_lang(message.chat.id)
        if lang == "id":
            await message.answer("🧪 Menjalankan backtest dari data historis... (sedang diproses, tunggu sebentar)",
                                 parse_mode="HTML")
        else:
            await message.answer("🧪 Running backtest on historical data... (please wait)",
                                 parse_mode="HTML")
        # load stored history; fetch fresh if storage is too short
        gold_ticks = storage.recent_ticks("GOLD", limit=20000)
        jd_ticks = storage.recent_ticks("JD10", limit=20000)
        if len(gold_ticks) < 800:
            from data.history import fetch_gold_history
            gold_ticks = fetch_gold_history(5)
        if len(jd_ticks) < 800:
            from data.history import fetch_jd10_history
            jd_ticks = fetch_jd10_history(2000)
        gold_res = run_backtest(gold_ticks, GoldEngine(), "GOLD",
                                eval_every=30, resolve_steps=20,
                                cost_pct=0.05, stop_pct=0.8, tp_pct=2.5)
        jd_res = run_backtest(jd_ticks, JD10Engine(), "JD10",
                              eval_every=30, resolve_steps=20,
                              cost_pct=0.15, stop_pct=0.8, tp_pct=2.5)
        report = format_report(gold_res, jd_res, lang)
        await message.answer(report, parse_mode="HTML")

    dp.message.register(start, Command("start"))
    dp.message.register(help_cmd, Command("help"))
    dp.message.register(lang_cmd, Command("lang"))
    dp.message.register(price_cmd, Command("price"))
    dp.message.register(asset_cmd, Command("gold", "jd10", "chart"))
    dp.message.register(signal_cmd, Command("signal"))
    dp.message.register(alert_cmd, Command("alert"))
    dp.message.register(stats_cmd, Command("stats"))
    dp.message.register(backtest_cmd, Command("backtest"))

    async def jd10_off_cmd(message: types.Message):
        """Turn off JD10 signal pushing (runtime toggle, no restart needed)."""
        handlers_jd10_enabled[0] = False
        lang = get_lang(message.chat.id)
        if lang == "id":
            await message.answer(
                "✅ <b>Sinyal JD10 dinonaktifkan</b>\n"
                "Bot tetap memonitor harga JD10, tapi tidak akan mengirim sinyal jual/beli.\n"
                "Gunakan /jd10on untuk mengaktifkan kembali.",
                parse_mode="HTML")
        else:
            await message.answer(
                "✅ <b>JD10 signals disabled</b>\n"
                "Bot still monitors JD10 prices but won't push buy/sell signals.\n"
                "Use /jd10on to re-enable.",
                parse_mode="HTML")

    async def jd10_on_cmd(message: types.Message):
        """Turn on JD10 signal pushing (runtime toggle)."""
        handlers_jd10_enabled[0] = True
        lang = get_lang(message.chat.id)
        if lang == "id":
            await message.answer(
                "✅ <b>Sinyal JD10 diaktifkan</b>\n"
                "Sinyal JD10 akan dikirim kembali ke grup.",
                parse_mode="HTML")
        else:
            await message.answer(
                "✅ <b>JD10 signals enabled</b>\n"
                "JD10 signals will be pushed to the group again.",
                parse_mode="HTML")

    async def heartbeat_cmd(message: types.Message):
        """Manually trigger a heartbeat / status message."""
        lang = get_lang(message.chat.id)
        if feed is not None:
            data = {s: _change_info(storage, feed, s) for s in config.SYMBOLS}
        else:
            data = {s: {"price": p} for s, p in get_prices().items()}
        await message.answer(heartbeat_message(data, lang, config), parse_mode="HTML")

    dp.message.register(jd10_off_cmd, Command("jd10off"))
    dp.message.register(jd10_on_cmd, Command("jd10on"))
    dp.message.register(heartbeat_cmd, Command("heartbeat"))

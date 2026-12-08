"""Rich, styled Telegram output: HTML-formatted messages + detailed charts."""
import datetime as dt
import html
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from signals.indicators import Signal, bollinger, build_candles, ema

ASSET_NAMES = {"GOLD": {"id": "Emas (XAU/USD)", "en": "Gold (XAU/USD)"},
               "JD10": {"id": "JD10 (Jump 10 Index)", "en": "JD10 (Jump 10 Index)"}}
DIRECTION = {"BUY": {"id": "BELI", "en": "BUY"}, "SELL": {"id": "JUAL", "en": "SELL"},
             "HOLD": {"id": "TUNGGU", "en": "WAIT"}}

C_GREEN = "#2ecc71"
C_RED = "#e74c3c"
C_ORANGE = "#f39c12"
C_BLUE = "#3498db"
C_PURPLE = "#9b59b6"
C_GRAY = "#95a5a6"


def esc(s) -> str:
    return html.escape(str(s))


def name(symbol: str, lang: str) -> str:
    return ASSET_NAMES[symbol][lang]


def dir_label(direction: str, lang: str) -> str:
    return DIRECTION[direction][lang]


def confidence_bar(conf: float) -> str:
    if conf >= 75:
        return "🟩"
    if conf >= 60:
        return "🟨"
    return "🟥"


def confidence_color(conf: float) -> str:
    if conf >= 75:
        return C_GREEN
    if conf >= 60:
        return C_ORANGE
    return C_RED


def dir_color(direction: str) -> str:
    return C_GREEN if direction == "BUY" else (C_RED if direction == "SELL" else C_GRAY)


def dir_emoji(direction: str) -> str:
    """Telegram-safe color cue (no <font> tags allowed in Telegram HTML)."""
    return {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}[direction]


def fmt_price(symbol: str, price: float) -> str:
    return f"{price:,.2f}"


def _detail_lines(sig: Signal, lang: str) -> str:
    """Build the detailed indicator breakdown from signal metadata."""
    l = "id" if lang == "id" else "en"
    m = sig.meta or {}
    lines = []
    if l == "id":
        if m.get("regime"):
            reg = {"up": "Naik (uptrend)", "down": "Turun (downtrend)", "range": "Sideways"}[m["regime"]]
            lines.append(f"🔹 <b>Regime:</b> {reg}")
        if m.get("rsi") is not None:
            rsi_v = m["rsi"]
            rsi_note = "oversold" if rsi_v < 35 else ("overbought" if rsi_v > 65 else "netral")
            lines.append(f"🔹 <b>RSI(14):</b> {rsi_v:.0f} ({rsi_note})")
        if m.get("ema9") is not None and m.get("ema21") is not None:
            lines.append(f"🔹 <b>EMA:</b> 9 = {m['ema9']:,.2f} · 21 = {m['ema21']:,.2f}")
        if sig.symbol == "JD10":
            if m.get("jumps_last_hour") is not None:
                lines.append(f"🔹 <b>Lonjakan (jump):</b> {m['jumps_last_hour']} terdeteksi")
            if m.get("z") is not None:
                lines.append(f"🔹 <b>Momentum z-score:</b> {m['z']:+.2f}")
            if m.get("drift") is not None:
                lines.append(f"🔹 <b>Drift:</b> {m['drift']:+.4f}")
            if m.get("quiet"):
                lines.append("🔹 <b>Risiko:</b> pasar tenang — lonjakan bisa datang")
        if m.get("support") and m.get("resistance"):
            lines.append(f"🔹 <b>Level kunci:</b> Support {m['support']:,.2f} · Resistance {m['resistance']:,.2f}")
        lines.append(f"🔹 <b>Alasan:</b> {esc(sig.reason)}")
    else:
        if m.get("regime"):
            reg = {"up": "Uptrend", "down": "Downtrend", "range": "Sideways"}[m["regime"]]
            lines.append(f"🔹 <b>Regime:</b> {reg}")
        if m.get("rsi") is not None:
            rsi_v = m["rsi"]
            rsi_note = "oversold" if rsi_v < 35 else ("overbought" if rsi_v > 65 else "neutral")
            lines.append(f"🔹 <b>RSI(14):</b> {rsi_v:.0f} ({rsi_note})")
        if m.get("ema9") is not None and m.get("ema21") is not None:
            lines.append(f"🔹 <b>EMA:</b> 9 = {m['ema9']:,.2f} · 21 = {m['ema21']:,.2f}")
        if sig.symbol == "JD10":
            if m.get("jumps_last_hour") is not None:
                lines.append(f"🔹 <b>Jumps:</b> {m['jumps_last_hour']} detected")
            if m.get("z") is not None:
                lines.append(f"🔹 <b>Momentum z-score:</b> {m['z']:+.2f}")
            if m.get("drift") is not None:
                lines.append(f"🔹 <b>Drift:</b> {m['drift']:+.4f}")
            if m.get("quiet"):
                lines.append("🔹 <b>Risk:</b> market quiet — jump may be coming")
        if m.get("support") and m.get("resistance"):
            lines.append(f"🔹 <b>Key levels:</b> Support {m['support']:,.2f} · Resistance {m['resistance']:,.2f}")
        lines.append(f"🔹 <b>Reason:</b> {esc(sig.reason)}")
    return "\n".join(lines)


def signal_message(sig: Signal, lang: str) -> str:
    """Detailed, styled signal card."""
    l = "id" if lang == "id" else "en"
    nm = esc(name(sig.symbol, l))
    d = dir_label(sig.direction, l)
    dc = dir_color(sig.direction)
    cc = confidence_color(sig.confidence)
    bar = confidence_bar(sig.confidence)
    pr = esc(fmt_price(sig.symbol, sig.price))
    now = dt.datetime.now().strftime("%H:%M:%S")

    if l == "id":
        header = (f"{bar} <b>{nm}</b>\n"
                  f"{dir_emoji(sig.direction)} <b>▶ SINYAL {d}</b> "
                  f"{bar} <b>Keyakinan {sig.confidence:.0f}%</b>")
        price_line = f"💲 <b>Harga:</b> <b>{pr}</b>　·　🕒 {now}"
        footer = ("⚠️ <i>Sinyal analisis — bukan saran finansial. "
                  "Synthetic index bersifat acak, selalu gunakan manajemen risiko.</i>")
    else:
        header = (f"{bar} <b>{nm}</b>\n"
                  f"{dir_emoji(sig.direction)} <b>▶ SIGNAL {d}</b> "
                  f"{bar} <b>Confidence {sig.confidence:.0f}%</b>")
        price_line = f"💲 <b>Price:</b> <b>{pr}</b>　·　🕒 {now}"
        footer = ("⚠️ <i>Analysis signal — not financial advice. "
                  "Synthetic indices are random, always use risk management.</i>")
    return f"{header}\n{price_line}\n\n{_detail_lines(sig, l)}\n\n{footer}"


def price_summary(data: dict, lang: str) -> str:
    """Styled price summary. data: {symbol: {price, change, period}}"""
    l = "id" if lang == "id" else "en"
    lines = ["📊 <b>" + ("RINGKASAN HARGA" if l == "id" else "PRICE SUMMARY") + "</b>"]
    for sym, d in data.items():
        p = d.get("price")
        if p is None:
            lines.append(f"• {esc(name(sym, l))}: <i>" + ("menunggu..." if l == "id" else "waiting...") + "</i>")
            continue
        nm = esc(name(sym, l))
        pr = esc(fmt_price(sym, p))
        chg = d.get("change")
        if chg is None:
            lines.append(f"• <b>{nm}</b>: {pr}")
            continue
        up = chg >= 0
        arrow = "📈" if up else "📉"
        sign = "+" if up else ""
        period = d.get("period", "")
        lines.append(
            f"• <b>{nm}</b>: <b>{pr}</b>　{arrow} "
            f"<b>{sign}{chg:.2f}%</b>"
            + (f" <i>({esc(period)})</i>" if period else "")
        )
    return "\n".join(lines)


def stats_message(stats: dict, lang: str) -> str:
    l = "id" if lang == "id" else "en"
    if stats["total"] == 0:
        return ("📈 <b>Statistik Sinyal</b>\n" if l == "id" else "📈 <b>Signal Stats</b>\n") + \
               ("Belum ada sinyal yang terresolusi." if l == "id"
                else "No resolved signals yet.")
    wins, total = stats["wins"], stats["total"]
    losses = total - wins
    rate = stats["win_rate"]
    avg_conf = stats["avg_confidence"]
    bar_len = 10
    filled = int(round(rate / 100 * bar_len))
    if l == "id":
        bar = "🟩" * filled + "🟥" * (bar_len - filled)
        return (f"📈 <b>Statistik Sinyal</b>\n"
                f"{bar} <b>{rate:.0f}%</b>\n\n"
                f"• Total terresolusi: <b>{total}</b>\n"
                f"• 🟩 Menang: <b>{wins}</b>　·　🟥 Rugi: <b>{losses}</b>\n"
                f"• Rata-rata keyakinan: <b>{avg_conf:.0f}%</b>")
    bar = "🟩" * filled + "🟥" * (bar_len - filled)
    return (f"📈 <b>Signal Stats</b>\n"
            f"{bar} <b>{rate:.0f}%</b>\n\n"
            f"• Resolved: <b>{total}</b>\n"
            f"• 🟩 Wins: <b>{wins}</b>　·　🟥 Losses: <b>{losses}</b>\n"
            f"• Avg confidence: <b>{avg_conf:.0f}%</b>")


def factor_attribution_message(factors: dict, symbol: str, lang: str) -> str:
    """Per-factor attribution: which algorithm/vote was right vs wrong."""
    l = "id" if lang == "id" else "en"
    nm = name(symbol, l)
    if l == "id":
        heading = f"🔬 <b>Atribusi Faktor — {nm}</b>\nSetiap algoritma yang memberikan vote arah, apakah benar atau salah:\n"
    else:
        heading = f"🔬 <b>Factor Attribution — {nm}</b>\nEach algorithm's directional vote — correct or wrong:\n"

    # sort by total descending
    sorted_factors = sorted(factors.items(), key=lambda x: x[1]["total"], reverse=True)
    lines = [heading]
    for fname, s in sorted_factors:
        correct, total = s["correct"], s["total"]
        rate = s["win_rate"]
        # color cues
        if rate >= 55:
            mark = "🟩"
        elif rate >= 45:
            mark = "🟡"
        else:
            mark = "🟥"
        # translate factor name
        if l == "id":
            label = f"• <b>{fname}</b>: {mark} benar {correct}/{total} ({rate:.0f}%)"
        else:
            label = f"• <b>{fname}</b>: {mark} correct {correct}/{total} ({rate:.0f}%)"
        lines.append(label)
    return "\n".join(lines)


def alert_message(symbol: str, price: float, target: float, lang: str) -> str:
    l = "id" if lang == "id" else "en"
    nm = esc(name(symbol, l))
    if l == "id":
        return (f"🔔 <b>ALER TERPENUHI</b>\n"
                f"<b>{nm}</b> menembus level target\n"
                f"🎯 Target: <b>{target:,.2f}</b>　→　💲 Harga saat ini: <b>{price:,.2f}</b>\n"
                f"✅ Alert dinonaktifkan.")
    return (f"🔔 <b>ALERT TRIGGERED</b>\n"
            f"<b>{nm}</b> crossed the target level\n"
            f"🎯 Target: <b>{target:,.2f}</b>　→　💲 Current price: <b>{price:,.2f}</b>\n"
            f"✅ Alert deactivated.")


def welcome_message(lang: str) -> str:
    if lang == "id":
        return ("👋 <b>Selamat datang di Bot Emas & JD10!</b>\n\n"
                "Bot ini memantau <b>Emas (XAU/USD)</b> dan <b>JD10 (Jump 10 Index)</b>, "
                "mengeluarkan sinyal ber-<i>keyakinan</i>, alert harga, dan chart yang ramah.\n\n"
                "📝 Ketik <b>/help</b> untuk melihat semua perintah.\n"
                "🔔 Sinyal baru akan diumumkan otomatis ke grup.")
    return ("👋 <b>Welcome to the Gold & JD10 Bot!</b>\n\n"
            "This bot monitors <b>Gold (XAU/USD)</b> and <b>JD10 (Jump 10 Index)</b>, "
            "delivering confidence-scored signals, price alerts, and friendly charts.\n\n"
            "📝 Type <b>/help</b> for the full command list.\n"
            "🔔 New signals are pushed to the group automatically.")


def help_message(lang: str) -> str:
    if lang == "id":
        return ("🛠 <b>DAFTAR PERINTAH</b>\n\n"
                "/gold — Harga & ringkasan analisis lengkap emas\n"
                "/jd10 — Harga & ringkasan analisis lengkap JD10\n"
                "/signal — Sinyal terbaik kedua aset\n"
                "/price — Ringkasan harga + perubahan\n"
                "/alert &lt;asset&gt; &lt;price&gt; — misal: <code>/alert gold 3250</code>\n"
                "/stats — Catatan akurasi sinyal yang sesungguhnya\n"
                "/lang id|en — Ganti bahasa\n"
                "/chart &lt;asset&gt; — Chart terbaru bergaya")
    return ("🛠 <b>COMMANDS</b>\n\n"
            "/gold — Full gold price & analysis summary\n"
            "/jd10 — Full JD10 price & analysis summary\n"
            "/signal — Best signal for both assets\n"
            "/price — Price summary + change\n"
            "/alert &lt;asset&gt; &lt;price&gt; — e.g. <code>/alert gold 3250</code>\n"
            "/stats — Real signal accuracy track record\n"
            "/lang id|en — Switch language\n"
            "/chart &lt;asset&gt; — Latest styled chart")


def make_chart_png(symbol: str, ticks, sig: Signal | None = None) -> bytes:
    """Detailed styled candle chart: candles, EMAs, S/R, signal marker."""
    candles = build_candles(ticks, interval_sec=60)
    if candles is None or len(candles) < 5:
        return b""
    close = candles["close"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=110)
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    # candlesticks
    x = np.arange(len(candles))
    for i, (_, row) in enumerate(candles.iterrows()):
        o, c = float(row["open"]), float(row["close"])
        lo, hi = float(row["low"]), float(row["high"])
        color = "#2ecc71" if c >= o else "#e74c3c"
        ax.vlines(i, lo, hi, color=color, lw=0.8, alpha=0.9)
        body_h = max(abs(c - o), (hi - lo) * 0.01)
        ax.add_patch(Rectangle((i - 0.32, min(o, c)), 0.64, body_h,
                               facecolor=color, edgecolor=color, lw=0.6))

    ax.plot(x, ema(close, 9).values, color="#f1c40f", lw=1.1, label="EMA 9")
    ax.plot(x, ema(close, 21).values, color="#3498db", lw=1.1, label="EMA 21")

    if sig and sig.meta:
        support, resistance = sig.meta.get("support"), sig.meta.get("resistance")
        if support and resistance:
            ax.axhline(support, color="#2ecc71", ls="--", lw=0.9, alpha=0.75, label="Support")
            ax.axhline(resistance, color="#e74c3c", ls="--", lw=0.9, alpha=0.75, label="Resistance")

    if sig:
        col = dir_color(sig.direction)
        ax.axhline(sig.price, color=col, ls=":", lw=1.2, alpha=0.8)
        arrow = "▲" if sig.direction == "BUY" else ("▼" if sig.direction == "SELL" else "●")
        ax.scatter([len(candles) - 1], [sig.price], color=col, s=60, zorder=5,
                   label=f"{sig.direction} {sig.confidence:.0f}%")
        ax.annotate(f"{arrow} {sig.direction} {sig.confidence:.0f}%",
                    xy=(len(candles) - 1, sig.price),
                    xytext=(-110, 20), textcoords="offset points",
                    color=col, fontsize=9, fontweight="bold")

    asset = ASSET_NAMES[symbol]["id"]
    sub = f"keyakinan {sig.confidence:.0f}% · {sig.direction}" if sig else "live"
    ax.set_title(f"{asset} — {dt.datetime.now().strftime('%H:%M')} ({sub})",
                 color="#ecf0f1", fontsize=11, fontweight="bold", loc="left")
    ax.legend(fontsize=7, loc="upper left", ncol=3, facecolor="#16213e",
              edgecolor="#34495e", labelcolor="#ecf0f1")
    ax.grid(alpha=0.15, color="#34495e")
    ax.tick_params(colors="#bdc3c7", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#34495e")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def heartbeat_message(data: dict, lang: str, config) -> str:
    """Heartbeat / alive message with current prices and bot status."""
    from datetime import datetime
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    if lang == "id":
        lines.append(f"🟢 <b>BOT BERAKSI — Heartbeat</b>")
        lines.append(f"🕒 {ts}")
        for sym, info in data.items():
            price = info.get("price", 0)
            change = info.get("change_pct", 0)
            icon = "📈" if change >= 0 else "📉"
            name_id = ASSET_NAMES.get(sym, {}).get("id", sym)
            lines.append(f"• <b>{esc(name_id)}</b>: <code>{price:,.2f}</code> {icon} <b>{change:+.2f}%</b>")
        jd_status = "✅ Aktif" if config.JD10_PUSH_SIGNALS else "💤 Nonaktif"
        lines.append(f"• JD10 sinyal: {jd_status}")
        lines.append("")
        lines.append("<i>Bot berjalan normal. Gunakan /price untuk detail, /stats untuk statistik.</i>")
    else:
        lines.append(f"🟢 <b>BOT ALIVE — Heartbeat</b>")
        lines.append(f"🕒 {ts}")
        for sym, info in data.items():
            price = info.get("price", 0)
            change = info.get("change_pct", 0)
            icon = "📈" if change >= 0 else "📉"
            name_en = ASSET_NAMES.get(sym, {}).get("en", sym)
            lines.append(f"• <b>{esc(name_en)}</b>: <code>{price:,.2f}</code> {icon} <b>{change:+.2f}%</b>")
        jd_status = "✅ On" if config.JD10_PUSH_SIGNALS else "💤 Off"
        lines.append(f"• JD10 signals: {jd_status}")
        lines.append("")
        lines.append("<i>Bot running normally. Use /price for details, /stats for stats.</i>")
    return "\n".join(lines)

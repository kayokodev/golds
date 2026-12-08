"""Backtest framework: run the signal engines over historical data and
report honest performance metrics.

Method:
- Evaluate the engine every `eval_every` ticks on a rolling window.
- When a signal fires (not HOLD, confidence >= min_conf), record the entry.
- Resolve `resolve_steps` evaluation steps later: BUY wins if price moved
  >= +0.1%, SELL wins if <= -0.1% (same rule as the live /stats tracker).
- Metrics: win rate, expectancy, profit factor, average confidence, etc.

Transaction costs are modeled via cost_pct (applied per trade), and stop-loss /
take-profit levels are simulated intra-trade. Results remain backtest estimates,
not financial advice.
"""
from dataclasses import dataclass, field

from signals.indicators import Signal


@dataclass
class Trade:
    direction: str
    confidence: float
    entry: float
    exit: float
    outcome: str  # win / loss / open
    pct: float = 0.0      # raw price change %
    net: float = 0.0      # price change % after transaction costs
    votes: dict | None = None  # per-factor vote breakdown (e.g. {"EMA":"BUY",...})


@dataclass
class BacktestResult:
    symbol: str
    trades: list[Trade] = field(default_factory=list)
    evaluations: int = 0

    @property
    def resolved(self) -> list[Trade]:
        return [t for t in self.trades if t.outcome in ("win", "loss")]

    @property
    def open_count(self) -> int:
        return sum(1 for t in self.trades if t.outcome == "open")

    def factor_accuracy(self) -> dict[str, dict]:
        """Per-factor win rate from resolved trades.

        A factor is correct if its vote direction matches the ACTUAL price
        movement direction, accounting for the trade's direction:
          BUY win  -> price up  -> BUY votes correct
          BUY loss -> price down -> SELL votes correct
          SELL win -> price down -> SELL votes correct
          SELL loss -> price up  -> BUY votes correct
        """
        stats: dict[str, dict] = {}
        for t in self.resolved:
            if not t.votes:
                continue
            if t.direction == "BUY":
                price_dir = "BUY" if t.outcome == "win" else "SELL"
            else:
                price_dir = "SELL" if t.outcome == "win" else "BUY"
            for factor, vote_dir in t.votes.items():
                if vote_dir not in ("BUY", "SELL"):
                    continue
                if factor not in stats:
                    stats[factor] = {"correct": 0, "total": 0}
                stats[factor]["total"] += 1
                stats[factor]["correct"] += 1 if vote_dir == price_dir else 0
        out = {}
        for f, s in stats.items():
            out[f] = {
                "correct": s["correct"],
                "total": s["total"],
                "win_rate": round(s["correct"] / s["total"] * 100, 1) if s["total"] else 0.0,
            }
        return out

    def metrics(self) -> dict:
        rs = self.resolved
        total = len(rs)
        if total == 0:
            return {"trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                    "avg_confidence": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
                    "expectancy_pct": 0.0, "profit_factor": 0.0,
                    "max_consec_losses": 0, "open": self.open_count,
                    "evaluations": self.evaluations}
        wins = [t for t in rs if t.outcome == "win"]
        losses = [t for t in rs if t.outcome == "loss"]
        win_rate = len(wins) / total * 100
        # use absolute NET move magnitudes (after costs; SELL wins negative)
        win_pcts = [abs(t.net) for t in wins]
        loss_pcts = [abs(t.net) for t in losses]
        gross_win = sum(win_pcts)
        gross_loss = sum(loss_pcts)
        max_consec = 0
        streak = 0
        for t in rs:
            streak = streak + 1 if t.outcome == "loss" else 0
            max_consec = max(max_consec, streak)
        return {
            "trades": total,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(win_rate, 1),
            "avg_confidence": round(sum(t.confidence for t in rs) / total, 1),
            "avg_win_pct": round(gross_win / len(wins), 3) if wins else 0.0,
            "avg_loss_pct": round(gross_loss / len(losses), 3) if losses else 0.0,
            "expectancy_pct": round(win_rate / 100 * (gross_win / len(wins) if wins else 0)
                                    - (1 - win_rate / 100) * (gross_loss / len(losses) if losses else 0), 3),
            "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
            "max_consec_losses": max_consec,
            "open": self.open_count,
            "evaluations": self.evaluations,
        }


def run_backtest(ticks, engine, symbol: str, eval_every: int = 30,
                 resolve_steps: int = 10, window: int = 300,
                 min_conf: float = 0.0, cost_pct: float = 0.0,
                 stop_pct: float = 0.0, tp_pct: float = 0.0,
                 atr_stop_mult: float = 0.0, atr_tp_mult: float = 0.0) -> BacktestResult:
    """Run `engine` over historical ticks and record signal outcomes.

    cost_pct: transaction cost as % of stake per trade (spread/fees).
    stop_pct / tp_pct: intra-trade stop-loss and take-profit levels (% from
    entry). If either level is hit before the resolution horizon, the trade
    closes there — this models real risk management.
    atr_stop_mult / atr_tp_mult: when >0, compute stop/tp in price units from
    the signal's ATR (ATR * multiplier) instead of the fixed % levels. The
    engine must expose 'atr' in signal.meta. Use one method per run.
    """
    result = BacktestResult(symbol=symbol)
    n = len(ticks)
    if n < window + eval_every * resolve_steps:
        return result

    trades: list[Trade] = []
    eval_idx = window
    while eval_idx < n:
        window_ticks = ticks[max(0, eval_idx - window):eval_idx]
        sig: Signal = engine.analyze(window_ticks)
        result.evaluations += 1
        if sig.direction != "HOLD" and sig.confidence >= min_conf:
            entry_idx = eval_idx
            horizon_idx = min(n, eval_idx + eval_every * resolve_steps)
            entry_price = sig.price

            # stop / target levels (fixed % or ATR-based)
            if atr_stop_mult > 0 or atr_tp_mult > 0:
                sig_atr = float(sig.meta.get("atr", 0.0)) if sig.meta else 0.0
                if sig_atr <= 0:
                    eval_idx += eval_every
                    continue  # no ATR available; skip ATR-based stop config
                stop_dist = sig_atr * atr_stop_mult if atr_stop_mult > 0 else sig_atr * 0.0
                tp_dist = sig_atr * atr_tp_mult if atr_tp_mult > 0 else sig_atr * 0.0
                if sig.direction == "BUY":
                    stop_lvl = entry_price - stop_dist
                    tp_lvl = entry_price + tp_dist
                else:
                    stop_lvl = entry_price + stop_dist
                    tp_lvl = entry_price - tp_dist
            else:
                if sig.direction == "BUY":
                    stop_lvl = entry_price * (1 - stop_pct / 100)
                    tp_lvl = entry_price * (1 + tp_pct / 100)
                else:
                    stop_lvl = entry_price * (1 + stop_pct / 100)
                    tp_lvl = entry_price * (1 - tp_pct / 100)

            exit_idx = horizon_idx
            outcome = None
            stop_active = stop_pct > 0 or atr_stop_mult > 0
            tp_active = tp_pct > 0 or atr_tp_mult > 0
            for i in range(entry_idx, horizon_idx):
                p = ticks[i][1]
                if stop_active and ((sig.direction == "BUY" and p <= stop_lvl) or
                                    (sig.direction == "SELL" and p >= stop_lvl)):
                    exit_idx, outcome = i, "loss"
                    break
                if tp_active and ((sig.direction == "BUY" and p >= tp_lvl) or
                                 (sig.direction == "SELL" and p <= tp_lvl)):
                    exit_idx, outcome = i, "win"
                    break

            if outcome is None:
                exit_price = ticks[horizon_idx - 1][1]
                pct = (exit_price - entry_price) / entry_price * 100
                outcome = ("win" if ((sig.direction == "BUY" and pct >= 0.1) or
                                     (sig.direction == "SELL" and pct <= -0.1))
                           else "loss")
                if horizon_idx >= n:
                    outcome = "open"

            exit_price = ticks[exit_idx - 1][1]
            pct = (exit_price - entry_price) / entry_price * 100
            net = pct - cost_pct if sig.direction == "BUY" else pct + cost_pct
            trades.append(Trade(sig.direction, sig.confidence, entry_price,
                               exit_price, outcome, pct, net,
                               votes=sig.meta.get("votes") if sig.meta else None))
        eval_idx += eval_every
    result.trades = trades
    return result


def format_report(gold: BacktestResult, jd10: BacktestResult, lang: str = "id") -> str:
    """Styled HTML report for Telegram."""
    l = "id" if lang == "id" else "en"

    def block(res: BacktestResult) -> str:
        m = res.metrics()
        nm = "Emas (XAU/USD)" if res.symbol == "GOLD" else "JD10 (Jump 10 Index)"
        if m["trades"] == 0:
            note = ("📉 Belum cukup data untuk backtest." if l == "id"
                    else "📉 Not enough data for backtest.")
            return f"📊 <b>{nm}</b>\n{note}"
        pf = m["profit_factor"]
        pf_str = f"<b>{pf}</b>" if pf is not None else "<i>n/a</i>"
        if l == "id":
            return (f"📊 <b>{nm}</b>\n"
                    f"• Sinyal tercatat: <b>{m['trades']}</b> "
                    f"(terseslesaikan {m['trades']}, terbuka {m['open']})\n"
                    f"• 🟩 Menang: <b>{m['wins']}</b>　·　🟥 Rugi: <b>{m['losses']}</b>\n"
                    f"• Win rate: <b>{m['win_rate']}%</b>　·　Rata-rata keyakinan: <b>{m['avg_confidence']}%</b>\n"
                    f"• Rata-rata menang: <b>+{m['avg_win_pct']}%</b>　·　Rata-rata rugi: <b>-{m['avg_loss_pct']}%</b>\n"
                    f"• Expectancy: <b>{m['expectancy_pct']}%</b>　·　Profit factor: {pf_str}\n"
                    f"• Maks loss beruntun: <b>{m['max_consec_losses']}</b>")
        return (f"📊 <b>{nm}</b>\n"
                f"• Signals: <b>{m['trades']}</b> (resolved {m['trades']}, open {m['open']})\n"
                f"• 🟩 Wins: <b>{m['wins']}</b>　·　🟥 Losses: <b>{m['losses']}</b>\n"
                f"• Win rate: <b>{m['win_rate']}%</b>　·　Avg confidence: <b>{m['avg_confidence']}%</b>\n"
                f"• Avg win: <b>+{m['avg_win_pct']}%</b>　·　Avg loss: <b>-{m['avg_loss_pct']}%</b>\n"
                f"• Expectancy: <b>{m['expectancy_pct']}%</b>　·　Profit factor: {pf_str}\n"
                f"• Max consecutive losses: <b>{m['max_consec_losses']}</b>")

    def factor_block(res: BacktestResult) -> str:
        fa = res.factor_accuracy()
        if not fa:
            return ""
        if l == "id":
            lines = ["🔬 <b>Atribusi Faktor</b> — algoritma mana yang benar:"]
            for fname, s in sorted(fa.items(), key=lambda x: x[1]["total"], reverse=True):
                rate = s["win_rate"]
                mark = "🟩" if rate >= 55 else "🟡" if rate >= 45 else "🟥"
                lines.append(f"• <b>{fname}</b>: {mark} {s['correct']}/{s['total']} ({rate:.0f}%)")
        else:
            lines = ["🔬 <b>Factor Attribution</b> — which algorithms were right:"]
            for fname, s in sorted(fa.items(), key=lambda x: x[1]["total"], reverse=True):
                rate = s["win_rate"]
                mark = "🟩" if rate >= 55 else "🟡" if rate >= 45 else "🟥"
                lines.append(f"• <b>{fname}</b>: {mark} {s['correct']}/{s['total']} ({rate:.0f}%)")
        return "\n".join(lines)

    disclaimer = ("⚠️ <i>Backtest menggunakan data historis dengan aturan resolution "
                  "sama seperti sinyal live. Sudah mencakup biaya transaksi — hasil "
                  "aktual bisa lebih rendah. Bukan saran finansial.</i>"
                  if l == "id" else
                  "⚠️ <i>Backtest uses historical data with the same resolution rule as "
                  "live signals. Includes transaction costs — real results may be lower. "
                  "Not financial advice.</i>")
    return f"🧪 <b>HASIL BACKTEST</b>\n\n{block(gold)}{factor_block(gold)}\n\n{block(jd10)}{factor_block(jd10)}\n\n{disclaimer}"


def format_report_plain(gold: BacktestResult, jd10: BacktestResult) -> str:
    """Plain-text report for the CLI."""
    lines = ["=" * 52, "BACKTEST REPORT", "=" * 52]
    for res in (gold, jd10):
        m = res.metrics()
        lines.append(f"\n[{res.symbol}]")
        if m["trades"] == 0:
            lines.append("  Not enough data for backtest.")
            continue
        lines.append(f"  Signals      : {m['trades']} (open: {m['open']})")
        lines.append(f"  Wins/Losses  : {m['wins']} / {m['losses']}")
        lines.append(f"  Win rate     : {m['win_rate']}%")
        lines.append(f"  Avg confidence: {m['avg_confidence']}%")
        lines.append(f"  Avg win/loss : +{m['avg_win_pct']}% / -{m['avg_loss_pct']}%")
        lines.append(f"  Expectancy   : {m['expectancy_pct']}%")
        lines.append(f"  Profit factor: {m['profit_factor']}")
        lines.append(f"  Max consec losses: {m['max_consec_losses']}")
        # Factor attribution
        fa = res.factor_accuracy()
        if fa:
            lines.append("  Factor Attribution (which algorithms were right):")
            for fname, s in sorted(fa.items(), key=lambda x: x[1]["total"], reverse=True):
                rate = s["win_rate"]
                mark = "OK" if rate >= 55 else "~" if rate >= 45 else "XX"
                lines.append(f"    {fname:12s} {mark}  {s['correct']}/{s['total']} ({rate:.0f}%)")
    lines.append("\nNote: includes transaction costs; not financial advice.")
    return "\n".join(lines)

"""Standalone backtest: fetch history, run both engines, print the report.

Usage:
    python backtest.py            # default: 5 days gold, 2000 JD10 ticks
    python backtest.py --gold-days 10 --jd10-ticks 2000
"""
import argparse
import sys

from config import config
from data.history import fetch_gold_history, fetch_jd10_history
from signals.backtest import format_report_plain, run_backtest
from signals.gold_engine import GoldEngine
from signals.jd10_engine import JD10Engine


def main():
    ap = argparse.ArgumentParser(description="Backtest the gold & JD10 signal engines")
    ap.add_argument("--gold-days", type=int, default=5, help="days of gold history")
    ap.add_argument("--jd10-ticks", type=int, default=2000, help="JD10 ticks to fetch")
    ap.add_argument("--eval-every", type=int, default=30, help="evaluate every N ticks")
    ap.add_argument("--resolve-steps", type=int, default=20, help="resolve N eval steps later")
    ap.add_argument("--cost-gold", type=float, default=0.05, help="gold cost %% per trade")
    ap.add_argument("--cost-jd10", type=float, default=0.15, help="JD10 cost %% per trade")
    ap.add_argument("--stop", type=float, default=0.8, help="stop-loss %% from entry")
    ap.add_argument("--tp", type=float, default=2.5, help="take-profit %% from entry")
    ap.add_argument("--atr-stop", type=float, default=0.0, help="ATR stop multiplier (0=use --stop %%)")
    ap.add_argument("--atr-tp", type=float, default=0.0, help="ATR take-profit multiplier (0=use --tp %%)")
    ap.add_argument("--no-di-filter", action="store_true", help="disable +DI/-DI direction filter on gold")
    ap.add_argument("--bos-weight", type=float, default=0.0, help="BoS vote weight (0=disabled)")
    ap.add_argument("--bos-swing", type=int, default=5, help="BoS swing lookback bars")
    ap.add_argument("--bos-break", type=float, default=0.0005, help="BoS min break pct")
    ap.add_argument("--no-stationary", action="store_true", help="disable stationary price features")
    ap.add_argument("--norm-macd", action="store_true", help="enable ATR-normalized MACD vote (off by default)")
    ap.add_argument("--zscore-ema", action="store_true", help="enable z-score EMA200 vote (off by default)")
    ap.add_argument("--pct-rank", action="store_true", help="enable percent-rank range vote (off by default)")
    ap.add_argument("--vol-gate-low", type=float, default=1.5, help="fire gate multiplier in low vol")
    ap.add_argument("--vol-gate-normal", type=float, default=1.5, help="fire gate multiplier in normal vol")
    ap.add_argument("--vol-gate-high", type=float, default=2.5, help="fire gate multiplier in high vol")
    ap.add_argument("--pct-rank-extreme", type=float, default=90.0, help="percent-rank extreme threshold")
    ap.add_argument("--zscore-threshold", type=float, default=0.5, help="z-score EMA200 threshold")
    args = ap.parse_args()

    print(f"[backtest] fetching gold history ({args.gold_days}d)...")
    gold_ticks = fetch_gold_history(args.gold_days)
    print(f"[backtest] gold: {len(gold_ticks)} ticks")

    print(f"[backtest] fetching JD10 history ({args.jd10_ticks} ticks)...")
    jd_ticks = fetch_jd10_history(args.jd10_ticks)
    print(f"[backtest] JD10: {len(jd_ticks)} ticks")

    stop_desc = f"ATR {args.atr_stop}x" if args.atr_stop > 0 else f"{args.stop}%"
    tp_desc = f"ATR {args.atr_tp}x" if args.atr_tp > 0 else f"{args.tp}%"
    print(f"[backtest] running engines (eval every {args.eval_every} ticks, "
          f"resolve after {args.resolve_steps} steps, stop {stop_desc} / tp {tp_desc}, "
          f"costs gold {args.cost_gold}% / JD10 {args.cost_jd10}%)...")
    gold_engine = GoldEngine(use_di_filter=not args.no_di_filter,
                              bos_weight=args.bos_weight,
                              bos_swing_lookback=args.bos_swing,
                              bos_min_break_pct=args.bos_break,
                              use_stationary=not args.no_stationary,
                              use_norm_macd=args.norm_macd,
                              use_zscore_ema=args.zscore_ema,
                              use_pct_rank=args.pct_rank,
                              vol_gate_low=args.vol_gate_low,
                              vol_gate_normal=args.vol_gate_normal,
                              vol_gate_high=args.vol_gate_high,
                              pct_rank_extreme=args.pct_rank_extreme,
                              zscore_ema_threshold=args.zscore_threshold)
    gold_res = run_backtest(gold_ticks, gold_engine, "GOLD",
                            eval_every=args.eval_every,
                            resolve_steps=args.resolve_steps,
                            cost_pct=args.cost_gold,
                            stop_pct=args.stop, tp_pct=args.tp,
                            atr_stop_mult=args.atr_stop, atr_tp_mult=args.atr_tp)
    if not jd_ticks:
        print("[backtest] JD10: no data — skipping JD10 backtest. "
              "Gold results below are still valid.")
        from signals.backtest import BacktestResult
        jd_res = BacktestResult(symbol="JD10")
    else:
        jd_res = run_backtest(jd_ticks, JD10Engine(), "JD10",
                              eval_every=args.eval_every,
                              resolve_steps=args.resolve_steps,
                              cost_pct=args.cost_jd10,
                              stop_pct=args.stop, tp_pct=args.tp,
                              atr_stop_mult=args.atr_stop, atr_tp_mult=args.atr_tp)

    report = format_report_plain(gold_res, jd_res)
    print(report)

    out_path = "backtest_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n[backtest] report saved to {out_path}")


if __name__ == "__main__":
    sys.exit(main())

"""End-to-end test of the signal pipeline using demo (simulated) data."""
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")
os.environ.setdefault("DEMO_MODE", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot.formatting import (make_chart_png, price_summary, signal_message,
                            stats_message)
from config import config
from data.deriv_feed import TickFeed
from signals.ensemble import Ensemble
from signals.gold_engine import GoldEngine
from signals.jd10_engine import JD10Engine
from storage import Storage

print("=== 1. Demo feed (simulated ticks) ===")
feed = TickFeed()
feed.start()
time.sleep(25)
feed.stop()

for sym in config.SYMBOLS:
    ticks = feed.history(sym, 300)
    print(f"  {sym}: {len(ticks)} ticks, last price = {ticks[-1][1]:.2f}")
assert len(feed.history("GOLD")) > 20, "GOLD feed empty"
assert len(feed.history("JD10")) > 20, "JD10 feed empty"

print("\n=== 2. Signal engines ===")
gold = GoldEngine().analyze(feed.history("GOLD", 300))
jd = JD10Engine().analyze(feed.get_jd10_candles())
print("  GOLD :", gold.as_dict())
print("  JD10 :", jd.as_dict())
assert gold.direction in ("BUY", "SELL", "HOLD")
assert 0 <= gold.confidence <= 100
assert jd.direction in ("BUY", "SELL", "HOLD")
assert 0 <= jd.confidence <= 100

print("\n=== 3. Ensemble gating ===")
ens = Ensemble(min_confidence=config.MIN_SIGNAL_CONFIDENCE)
sigs = ens.analyze_all({s: feed.history(s, 300) for s in config.SYMBOLS},
                       jd10_candles=feed.get_jd10_candles())
print("  Passed gate:", [s.as_dict() for s in sigs])

print("\n=== 4. Styled formatting (ID + EN) ===")
for lang in ("id", "en"):
    print(f"--- {lang} ---")
    print(signal_message(gold, lang))
    print(price_summary({"GOLD": {"price": gold.price, "change": 1.23, "period": "24 jam"},
                        "JD10": {"price": jd.price, "change": -0.45, "period": "24 jam"}}, lang))
print(stats_message({"total": 12, "wins": 7, "win_rate": 58.3, "avg_confidence": 64.0}, "id"))

print("\n=== 5. Chart generation ===")
png = make_chart_png("GOLD", feed.history("GOLD", 300), gold)
assert png and len(png) > 1000, "chart PNG too small"
print(f"  chart PNG: {len(png)} bytes ✓")
png2 = make_chart_png("JD10", feed.history("JD10", 300), jd)
print(f"  JD10 chart: {len(png2)} bytes ✓")

print("\n=== 6. Storage (signal log + stats) ===")
_db = "/tmp/test_bot.db"
if os.path.exists(_db):
    os.remove(_db)  # fresh DB for a repeatable assertion
st = Storage(_db)
st.save_ticks("GOLD", int(time.time()), gold.price)
sid = st.log_signal("GOLD", "BUY", gold.confidence, gold.price, "test", time.time())
st.resolve_signal(sid, "win")
st.log_signal("JD10", "SELL", jd.confidence, jd.price, "test2", time.time())
sid2 = st.log_signal("JD10", "SELL", jd.confidence, jd.price, "test3", time.time())
st.resolve_signal(sid2, "loss")
print("  stats:", st.signal_stats())
print("  gold:", st.signal_stats("GOLD"))
print("  jd10:", st.signal_stats("JD10"))
assert st.signal_stats()["total"] == 2

print("\n✅ ALL PIPELINE TESTS PASSED")

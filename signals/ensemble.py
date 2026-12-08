"""Ensemble: combine engine signals, gate by confidence, dedupe with cooldown."""
import time

from config import config
from signals.gold_engine import GoldEngine
from signals.jd10_engine import JD10Engine
from signals.indicators import Signal


class Ensemble:
    def __init__(self, min_confidence: int = 60, cooldown_sec: int = 300,
                 jd10_min_confidence: int | None = None):
        self.min_confidence = min_confidence
        self.jd10_min_confidence = (
            jd10_min_confidence
            if jd10_min_confidence is not None
            else config.JD10_MIN_SIGNAL_CONFIDENCE
        )
        self.cooldown_sec = cooldown_sec
        self.gold = GoldEngine()
        self.jd10 = JD10Engine()
        self._last_push = {}  # symbol -> (direction, epoch)

    def analyze_all(self, ticks_by_symbol: dict) -> list[Signal]:
        signals = []
        for sym, ticks in ticks_by_symbol.items():
            if not ticks:
                continue
            engine = self.gold if sym == config.GOLD_SYMBOL else self.jd10
            sig = engine.analyze(ticks)
            sig = self._gate(sig)
            if sig:
                signals.append(sig)
        return signals

    def _gate(self, sig: Signal) -> Signal | None:
        """Filter weak signals and duplicate pushes within the cooldown window."""
        now = time.time()
        min_conf = (self.min_confidence if sig.symbol == config.GOLD_SYMBOL
                    else self.jd10_min_confidence)
        if sig.direction == "HOLD" or sig.confidence < min_conf:
            return None
        last = self._last_push.get(sig.symbol)
        if last and last[0] == sig.direction and now - last[1] < self.cooldown_sec:
            return None
        self._last_push[sig.symbol] = (sig.direction, now)
        return sig

    def reset_cooldowns(self):
        self._last_push.clear()

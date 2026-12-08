"""JD10 (Jump 10 Index) signal engine — statistical microstructure.

JD10 is a cryptographically random synthetic index: short-term direction is
unpredictable by design. Honest approach:

- Jumps are NOT traded directionally (a jump's direction is random). They are
  used as context and risk information only.
- Directional edge comes from short-term tick momentum and drift computed on
  NON-jump ticks, which have measurable persistence.
- Confidence is calibrated to absolute factor strength and capped low, because
  the underlying series is random — the bot never claims high certainty.
"""
import time

import numpy as np

from config import config
from signals.indicators import Signal


class JD10Engine:
    NAME = "JD10"

    def __init__(self, z_threshold: float = 0.6, z_weight: float = 1.5,
                 drift_threshold_std: float = 0.3, drift_weight: float = 1.2,
                 fire_gate: float = 0.8, conf_cap: float = 60.0):
        self.z_threshold = z_threshold
        self.z_weight = z_weight
        self.drift_threshold_std = drift_threshold_std
        self.drift_weight = drift_weight
        self.fire_gate = fire_gate
        self.conf_cap = conf_cap

    def analyze(self, ticks) -> Signal:
        if len(ticks) < 30:
            price = ticks[-1][1] if ticks else 0.0
            return Signal(config.JD10_SYMBOL, "HOLD", 0.0, price,
                          "Data minim, tunggu lebih banyak tick.")

        quotes = np.array([q for _, q in ticks], dtype=float)
        price = float(quotes[-1])
        diffs = np.diff(quotes)

        # --- 1) Jump detection (moves > 3x trailing mean absolute change) ---
        mad = float(np.mean(np.abs(diffs))) or 1e-9
        threshold = 3.0 * mad
        jump_mask = np.abs(diffs) > threshold
        jumps = np.where(jump_mask)[0]
        notes = []
        if len(jumps) > 0:
            ticks_since = len(diffs) - 1 - jumps[-1]
            notes.append(f"lonjakan {jumps_since(ticks_since)} tick lalu")

        # --- 2) Momentum & drift on CLEAN ticks (jumps excluded) ---
        clean = diffs[~jump_mask]
        votes = {"BUY": 0.0, "SELL": 0.0}
        breakdown = {}

        if len(clean) >= 10:
            # tick scale (robust: median absolute deviation)
            med = float(np.median(np.abs(clean - np.median(clean)))) or 1e-9
            std = float(np.std(clean)) or 1e-9

            # momentum: average of last 10 clean diffs vs 0 (z on standard error)
            recent10 = clean[-10:]
            m10 = float(np.mean(recent10))
            z = m10 / (std / np.sqrt(10)) if std > 0 else 0.0
            if abs(z) > self.z_threshold:
                w = min(self.z_weight, abs(z) * 0.5)
                if z > 0:
                    votes["BUY"] += w
                    breakdown["Momentum"] = "BUY"
                else:
                    votes["SELL"] += w
                    breakdown["Momentum"] = "SELL"
                notes.append(f"momentum z={z:+.2f}")
            else:
                breakdown["Momentum"] = "NEUTRAL"

            # drift: recent 60-tick mean vs full mean (sustained bias)
            recent = clean[-60:] if len(clean) >= 60 else clean
            full_mean = float(np.mean(clean))
            recent_mean = float(np.mean(recent))
            drift = recent_mean - full_mean
            if abs(drift) > std * self.drift_threshold_std:
                w = min(self.drift_weight, abs(drift) / (std * self.drift_threshold_std) * 0.5)
                if drift > 0:
                    votes["BUY"] += w
                    breakdown["Drift"] = "BUY"
                else:
                    votes["SELL"] += w
                    breakdown["Drift"] = "SELL"
                notes.append("drift terdeteksi")
            else:
                breakdown["Drift"] = "NEUTRAL"

        # --- 3) Quiet probability: long quiet time raises jump risk ---
        quiet_factor = 1.0
        if len(jumps) > 0:
            gaps = np.diff(jumps)
            mean_gap = float(np.mean(gaps)) if len(gaps) else 200.0
            ticks_since = len(diffs) - 1 - jumps[-1]
            if ticks_since > 2 * mean_gap and mean_gap > 20:
                quiet_factor = 0.6
                notes.append("sedang tenang, risiko lonjakan meningkat")

        votes["BUY"] *= quiet_factor
        votes["SELL"] *= quiet_factor
        breakdown["Quiet"] = "RISK" if quiet_factor < 1.0 else "NEUTRAL"

        total = votes["BUY"] + votes["SELL"]
        if total < self.fire_gate:
            return Signal(config.JD10_SYMBOL, "HOLD", min(40.0, total * 25), price,
                          "Kondisi netral, tunggu momentum setelah lonjakan untuk konfirmasi.",
                          {"jumps_last_hour": len(jumps), "jump_recent": len(jumps) > 0,
                           "votes": breakdown})

        direction = "BUY" if votes["BUY"] >= votes["SELL"] else "SELL"
        net = abs(votes["BUY"] - votes["SELL"])
        # Honest calibration: capped low (random series), scaled by absolute
        # net weight and factor agreement — a single factor can never exceed ~35%.
        agreement = 0.5 + 0.5 * (net / total) if total > 0 else 0.5
        confidence = float(min(self.conf_cap,
                               round(12.0 + net * 14.0 * agreement * quiet_factor, 1)))
        reason = "JD10: " + ("; ".join(notes) if notes else "data mikrostatik netral")
        return Signal(config.JD10_SYMBOL, direction, confidence, price, reason,
                      {"jumps_last_hour": len(jumps), "z": z if len(clean) >= 10 else 0.0,
                       "drift": drift if len(clean) >= 10 else 0.0,
                       "quiet": quiet_factor < 1.0, "jump_recent": len(jumps) > 0,
                       "votes": breakdown})


def jumps_since(ticks_since: int) -> str:
    if ticks_since < 30:
        return "baru saja"
    if ticks_since < 120:
        return "beberapa tick lalu"
    return f"{ticks_since} tick lalu"

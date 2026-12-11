"""Market data feed for the bot.

- JD10: Deriv Options API public market-data endpoint (WebSocket, no auth):
  wss://api.derivws.com/trading/v1/options/ws/public
- GOLD: Yahoo Finance REST (GC=F), polled periodically over HTTPS, with
  historical warm-up.
- Demo mode: simulated market data (3h pre-filled history) for offline testing.

The feed runs background threads and pushes new ticks into per-symbol ring
buffers plus a callback for consumers (alerts / signal engine).
"""
import json
import random
import threading
import time

import requests
import websocket  # type: ignore

from config import config

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


class TickFeed:
    def __init__(self, on_tick=None):
        self.on_tick = on_tick
        self.buffers = {sym: [] for sym in config.SYMBOLS}
        self.prices = {sym: None for sym in config.SYMBOLS}
        self.pip_sizes = {sym: 2 for sym in config.SYMBOLS}
        self._lock = threading.Lock()
        self._ws = None
        self._stop = False
        self._demo_prices = {}
        self._demo_jump_timers = {}
        # JD10 V7.2: candle buffers for H1, M15, M5 (replaces tick-based engine)
        self.jd10_candles = {"H1": None, "M15": None, "M5": None}
        self._jd10_candle_lock = threading.Lock()
        # Persistent WebSocket connection for JD10 candles (avoids creating
        # 3 new connections every 15s, which triggers Cloudflare 520 rate-limiting)
        self._jd10_ws = None
        self._jd10_ws_lock = threading.Lock()
        self._jd10_backoff = 10  # seconds; exponential backoff on failures

    # ---------- public API ----------
    def start(self):
        if config.DEMO_MODE:
            self._log("DEMO MODE: using simulated market data")
            for sym in config.SYMBOLS:
                self._demo_prices[sym] = 2000.0 if sym == config.GOLD_SYMBOL else 1000.0
                self._demo_jump_timers[sym] = time.time() + 30
            self._demo_prefill()
            threading.Thread(target=self._demo_loop, daemon=True).start()
        else:
            threading.Thread(target=self._gold_poll_loop, daemon=True).start()
            threading.Thread(target=self._gold_history_warmup, daemon=True).start()
            threading.Thread(target=self._live_loop, daemon=True).start()

    def stop(self):
        self._stop = True
        self._close_jd10_ws()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass

    def latest(self, symbol: str):
        with self._lock:
            return self.prices.get(symbol)

    def history(self, symbol: str, limit: int = 500):
        with self._lock:
            return list(self.buffers.get(symbol, []))

    def pip_size(self, symbol: str) -> int:
        with self._lock:
            return self.pip_sizes.get(symbol, 2)

    # ---------- JD10: Deriv candle fetcher (V7.2) ----------
    def _live_loop(self):
        """Fetch JD10 candles (H1/M15/M5) periodically for the V7.2 engine.

        Uses a persistent WebSocket connection — all 3 timeframe requests
        are sent over a single connection, avoiding the Cloudflare 520
        rate-limiting that occurs when creating 3 new connections per cycle.
        Adds exponential backoff on failures.
        """
        while not self._stop:
            try:
                self._fetch_jd10_candles()
                self._jd10_backoff = 10  # reset backoff on success
            except Exception as e:
                self._log(f"jd10 candle fetch error: {e}")
                # Exponential backoff: 10s → 20s → 40s → max 60s
                self._jd10_backoff = min(60, self._jd10_backoff * 2)
                self._log(f"jd10 retry in {self._jd10_backoff}s (backoff)")
            if self._stop:
                break
            time.sleep(self._jd10_backoff)

    def _get_jd10_ws(self):
        """Get or create the persistent JD10 WebSocket connection."""
        with self._jd10_ws_lock:
            if self._jd10_ws is not None:
                return self._jd10_ws
            ws = websocket.create_connection(config.DERIV_WS_URL, timeout=20)
            self._jd10_ws = ws
            self._log("jd10 WebSocket connected")
            return ws

    def _close_jd10_ws(self):
        """Close the persistent JD10 WebSocket (will be recreated on next fetch)."""
        with self._jd10_ws_lock:
            if self._jd10_ws is not None:
                try:
                    self._jd10_ws.close()
                except Exception:
                    pass
                self._jd10_ws = None
                self._log("jd10 WebSocket closed")

    def _fetch_jd10_candles(self):
        """Fetch H1, M15, M5 candles from Deriv over a persistent WebSocket."""
        import pandas as pd

        ws = self._get_jd10_ws()
        requests = [("H1", 3600), ("M15", 900), ("M5", 300)]
        results = {}

        # Send all 3 requests and collect responses
        for tf_label, granularity in requests:
            payload = {
                "ticks_history": config.JD10_SYMBOL,
                "adjust_start_time": 1,
                "count": 200,
                "end": "latest",
                "style": "candles",
                "granularity": granularity,
            }
            ws.send(json.dumps(payload))
            resp = json.loads(ws.recv())
            if resp.get("error"):
                self._log(f"deriv error ({tf_label}): {resp['error']}")
                continue
            candles = resp.get("candles", [])
            if len(candles) < 60:
                self._log(f"jd10 {tf_label}: only {len(candles)} candles, skipping")
                continue
            df = pd.DataFrame(candles)
            df["epoch"] = df["epoch"].astype(int)
            for col in ["open", "high", "low", "close"]:
                df[col] = df[col].astype(float)
            df = df.sort_values("epoch").reset_index(drop=True)
            current_time = int(time.time())
            df = df[df["epoch"] + granularity <= current_time].copy()
            if len(df) < 60:
                continue
            results[tf_label] = df

        # Store results and update price from M5
        with self._jd10_candle_lock:
            for tf_label, df in results.items():
                self.jd10_candles[tf_label] = df
        if "M5" in results:
            last_row = results["M5"].iloc[-1]
            self._push(config.JD10_SYMBOL,
                       float(last_row["close"]),
                       int(last_row["epoch"]))

        # If we got at least one timeframe, keep the connection.
        # If ALL failed, close and reconnect next time (maybe stale connection).
        if not results:
            self._log("jd10: all timeframes failed, closing connection for reconnect")
            self._close_jd10_ws()
            raise RuntimeError("all JD10 timeframe fetches failed")

    def get_jd10_candles(self):
        """Return a copy of the current JD10 candle DataFrames.

        Returns None if no candles have been fetched yet (e.g. Deriv API
        is down or still warming up). This prevents None DataFrames from
        crashing the signal engine.
        """
        with self._jd10_candle_lock:
            candles = {k: (v.copy() if v is not None else None)
                       for k, v in self.jd10_candles.items()}
        # Return None if all timeframes are None (no data yet)
        if all(v is None for v in candles.values()):
            return None
        return candles

    # ---------- GOLD: Yahoo Finance (REST polling) ----------
    def _gold_poll_loop(self):
        while not self._stop:
            price = self._fetch_gold_price()
            if price is not None:
                self._push(config.GOLD_SYMBOL, price, int(time.time()))
            time.sleep(config.GOLD_POLL_INTERVAL_SEC)

    def _gold_history_warmup(self):
        """Fetch ~5 days of 1m candles and expand them into tick samples."""
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{config.GOLD_YAHOO_SYMBOL}"
            params = {"interval": "1m", "range": "5d"}
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=20)
            r.raise_for_status()
            data = r.json()["chart"]["result"][0]
            ts = data.get("timestamp", [])
            quote = data["indicators"]["quote"][0]
            closes = quote.get("close", [])
            epochs = [int(t) for t in ts]
            for i, epoch in enumerate(epochs):
                c = closes[i]
                if c is None:
                    continue
                # 4 samples per minute (open/high/low/close) -> candles rebuild cleanly
                for k in range(4):
                    self._push(config.GOLD_SYMBOL, c, epoch - (3 - k) * 15)
            self._log(f"gold history warm-up: {len(epochs)} 1m candles loaded")
        except Exception as e:
            self._log(f"gold history warm-up failed: {e}")

    def _fetch_gold_price(self):
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{config.GOLD_YAHOO_SYMBOL}"
            params = {"interval": "1m", "range": "1d"}
            r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=15)
            r.raise_for_status()
            result = r.json()["chart"].get("result")
            if not result:
                return None
            closes = result[0]["indicators"]["quote"][0].get("close", [])
            closes = [c for c in closes if c is not None]
            if not closes:
                return None
            return float(closes[-1])
        except Exception as e:
            self._log(f"gold poll error: {e}")
            return None

    # ---------- demo mode ----------
    def _demo_prefill(self):
        """Generate ~3 hours of synthetic tick history so indicators warm up instantly."""
        import pandas as pd
        now = int(time.time())
        ticks_per_min = 10
        for sym in config.SYMBOLS:
            start_price = 2000.0 if sym == config.GOLD_SYMBOL else 1000.0
            price = start_price
            rng = random.Random(hash(sym) & 0xFFFF)
            jump_every = 20 * ticks_per_min  # ~3 jumps/hour
            for i in range(3 * 60 * ticks_per_min):
                epoch = now - (3 * 60 * ticks_per_min - i) * 60 // ticks_per_min
                step = rng.gauss(0, 0.8) if sym == config.GOLD_SYMBOL else rng.gauss(0, 0.4)
                price = max(price + step, 1.0)
                if sym == config.JD10_SYMBOL and i % jump_every == 0:
                    price += rng.choice([-1, 1]) * rng.uniform(15, 35)
                self._push(sym, price, epoch)
            self._log(f"{sym} demo history pre-filled: {3*60} candles")

        # Build JD10 candle buffers (H1/M15/M5) from demo ticks for V7.2 engine
        if config.JD10_SYMBOL in self.buffers:
            jd_ticks = self.buffers[config.JD10_SYMBOL]
            for tf_label, tf_sec in [("H1", 3600), ("M15", 900), ("M5", 300)]:
                df = pd.DataFrame(jd_ticks, columns=["epoch", "close"])
                df["bucket"] = df["epoch"] // tf_sec
                agg = df.groupby("bucket").agg(
                    epoch=("epoch", "first"),
                    open=("close", "first"),
                    high=("close", "max"),
                    low=("close", "min"),
                    close=("close", "last"),
                ).reset_index()
                with self._jd10_candle_lock:
                    self.jd10_candles[tf_label] = agg
                self._log(f"JD10 demo candles ({tf_label}): {len(agg)} built")

    def _demo_loop(self):
        while not self._stop:
            for sym in config.SYMBOLS:
                self._demo_tick(sym)
            # Rebuild JD10 candles from the tick buffer every 5 seconds
            if (self.jd10_candles.get("M5") is not None
                    and self.jd10_candles["M5"].iloc[-1]["epoch"]
                    < int(time.time()) - 5 * 300):
                self._rebuild_demo_candles()
            time.sleep(1.0)

    def _rebuild_demo_candles(self):
        """Rebuild JD10 candle buffers from the current tick buffer."""
        import pandas as pd
        jd_ticks = self.buffers.get(config.JD10_SYMBOL, [])
        if len(jd_ticks) < 100:
            return
        for tf_label, tf_sec in [("H1", 3600), ("M15", 900), ("M5", 300)]:
            df = pd.DataFrame(jd_ticks, columns=["epoch", "close"])
            df["bucket"] = df["epoch"] // tf_sec
            agg = df.groupby("bucket").agg(
                epoch=("epoch", "first"),
                open=("close", "first"),
                high=("close", "max"),
                low=("close", "min"),
                close=("close", "last"),
            ).reset_index()
            with self._jd10_candle_lock:
                self.jd10_candles[tf_label] = agg

    def _demo_tick(self, symbol: str):
        price = self._demo_prices[symbol]
        if symbol == config.JD10_SYMBOL:
            if time.time() >= self._demo_jump_timers[symbol]:
                jump_dir = random.choice([-1, 1])
                price += jump_dir * random.uniform(20, 40)
                self._demo_jump_timers[symbol] = time.time() + random.uniform(40, 60)
            else:
                price += random.gauss(0, 0.6)
        else:
            price += random.gauss(0, 1.5)
        price = max(price, 1.0)
        self._demo_prices[symbol] = price
        self._push(symbol, price, int(time.time()))

    # ---------- shared ----------
    def _push(self, symbol: str, quote: float, epoch):
        with self._lock:
            buf = self.buffers[symbol]
            buf.append((epoch, quote))
            if len(buf) > config.TICK_BUFFER:
                del buf[: len(buf) - config.TICK_BUFFER]
            self.prices[symbol] = quote
        if self.on_tick:
            try:
                self.on_tick(symbol, quote, epoch)
            except Exception as e:
                self._log(f"on_tick handler error: {e}")

    @staticmethod
    def _log(msg):
        print(f"[feed] {msg}")

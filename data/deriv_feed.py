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

    # ---------- JD10: Deriv Options API (WebSocket) ----------
    def _live_loop(self):
        backoff = 2
        while not self._stop:
            try:
                self._ws = websocket.WebSocketApp(
                    config.DERIV_WS_URL,
                    on_message=self._on_ws_message,
                    on_open=self._on_ws_open,
                    on_error=self._on_ws_error,
                    on_close=self._on_ws_close,
                )
                backoff = 2
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                self._log(f"jd10 live loop error: {e}")
            if self._stop:
                break
            self._log(f"reconnecting JD10 in {backoff}s ...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)

    def _on_ws_open(self, ws):
        # public market data: no app_id required on the new endpoint
        ws.send(json.dumps({"ticks": config.JD10_SYMBOL, "subscribe": 1}))
        self._log(f"subscribed to {config.JD10_SYMBOL} (Deriv Options API)")

    def _on_ws_message(self, _ws, message):
        try:
            msg = json.loads(message)
        except ValueError:
            return
        if msg.get("error"):
            self._log(f"deriv error: {msg['error']}")
            return
        tick = msg.get("tick")
        if tick and tick.get("symbol") == config.JD10_SYMBOL and tick.get("quote") is not None:
            if tick.get("pip_size") is not None:
                with self._lock:
                    self.pip_sizes[config.JD10_SYMBOL] = tick["pip_size"]
            self._push(config.JD10_SYMBOL, tick["quote"], tick.get("epoch"))

    def _on_ws_error(self, _ws, error):
        self._log(f"ws error: {error}")

    def _on_ws_close(self, *_):
        self._log("ws closed")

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

    def _demo_loop(self):
        while not self._stop:
            for sym in config.SYMBOLS:
                self._demo_tick(sym)
            time.sleep(1.0)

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

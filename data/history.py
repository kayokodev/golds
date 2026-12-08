"""Historical data fetchers for backtesting.

- JD10: Deriv Options API ticks_history (returns a `prices` array; epochs
  reconstructed at 1-second spacing ending now).
- GOLD: Yahoo Finance 1m candles, expanded to 4 tick samples per minute.
"""
import json
import threading
import time

import requests
import websocket  # type: ignore

from config import config

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch_jd10_history(count: int = 2000, max_pages: int = 40) -> list[tuple[int, float]]:
    """Fetch JD10 ticks as (epoch, quote) pairs, paging backwards through
    ticks_history to build a longer history than the 2000-tick single-call cap.

    Returns an empty list on failure (with a printed warning) so callers can
    handle the no-data case gracefully.
    """
    def _fetch_page(end_epoch: int, page_size: int = 2000,
                    host_idx: int = 0) -> list[tuple[int, float]]:
        hosts = [
            config.DERIV_WS_URL,
            "wss://api.derivws.com/trading/v1/options/ws/public",
            "wss://ws.derivws.com/websockets/v3",
        ]
        url = hosts[host_idx % len(hosts)]
        page: list[tuple[int, float]] = []
        done = threading.Event()
        errors: list[str] = []

        def on_open(ws):
            ws.send(json.dumps({"ticks_history": "JD10", "count": page_size,
                                "end": str(end_epoch)}))

        def on_message(_ws, message):
            try:
                d = json.loads(message)
            except ValueError:
                return
            if d.get("msg_type") == "history":
                prices = d.get("history", {}).get("prices", [])
                for i, p in enumerate(prices):
                    page.append((end_epoch - (len(prices) - 1 - i), float(p)))
                done.set()
            elif "error" in d:
                errors.append(d.get("error", str(d)))

        def on_error(_ws, error):
            errors.append(str(error))

        def on_close(_ws, status_code, msg):
            errors.append(f"WS closed: code={status_code} msg={msg}")

        ws = websocket.WebSocketApp(url, on_open=on_open,
                                    on_message=on_message,
                                    on_error=on_error, on_close=on_close)
        t = threading.Thread(target=ws.run_forever,
                             kwargs={"ping_interval": 8, "ping_timeout": 6},
                             daemon=True)
        t.start()
        done.wait(timeout=20)
        try:
            ws.close()
        except Exception:
            pass
        if not page and errors:
            print(f"[history] JD10 fetch error ({url}): {'; '.join(errors)}")
        return page

    all_ticks: list[tuple[int, float]] = []
    end_epoch = int(time.time())

    # Try up to 3 attempts per page (with host rotation) before giving up
    for _ in range(max_pages):
        page = None
        for attempt in range(3):
            page = _fetch_page(end_epoch, host_idx=attempt)
            if page:
                break
            time.sleep(2)  # brief pause before retry
        if not page:
            if not all_ticks:
                print(f"[history] JD10: no data returned from Deriv after retries. "
                      f"Possible causes: firewall/proxy blocking WebSocket, "
                      f"or Deriv unreachable from this network.")
                print(f"[history] Test with: python3 -c \"import websocket; "
                      f"ws=websocket.create_connection('wss://api.derivws.com/"
                      f"trading/v1/options/ws/public'); "
                      f"print(ws.recv())\"")
            break
        all_ticks = page + all_ticks  # page is older -> prepend
        end_epoch = page[0][0] - 1
        if len(all_ticks) >= count:
            all_ticks = all_ticks[-count:]
            break
    return all_ticks


def fetch_gold_history(days: int = 5) -> list[tuple[int, float]]:
    """Fetch Yahoo 1m candles and expand to 4 tick samples per minute."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{config.GOLD_YAHOO_SYMBOL}"
    params = {"interval": "1m", "range": f"{days}d"}
    r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=20)
    r.raise_for_status()
    data = r.json()["chart"]["result"][0]
    ts = data.get("timestamp", [])
    closes = data["indicators"]["quote"][0].get("close", [])
    ticks: list[tuple[int, float]] = []
    for i, epoch in enumerate(ts):
        c = closes[i]
        if c is None:
            continue
        e = int(epoch)
        for k in range(4):  # open/high/low/close samples per minute
            ticks.append((e - (3 - k) * 15, float(c)))
    return ticks

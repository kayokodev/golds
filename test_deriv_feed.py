"""Connectivity check: JD10 via Deriv Options API + gold via Yahoo Finance."""
import json
import threading
import time

import requests
import websocket  # type: ignore

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
GOLD_URL = "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1m&range=1d"

results = {"JD10": None, "GOLD": None}


def on_open(ws):
    print("WebSocket OPENED ✓")
    ws.send(json.dumps({"ticks": "JD10", "subscribe": 1}))


def on_message(ws, message):
    d = json.loads(message)
    if d.get("tick") and d["tick"].get("symbol") == "JD10":
        results["JD10"] = d["tick"]["quote"]
        print("JD10 tick:", d["tick"]["quote"])


def on_error(ws, err):
    print("WS ERROR:", str(err)[:120])


ws = websocket.WebSocketApp(WS_URL, on_open=on_open, on_message=on_message,
                            on_error=on_error)
threading.Timer(12, ws.close).start()
ws.run_forever(ping_interval=10, ping_timeout=8)

try:
    r = requests.get(GOLD_URL, headers={"User-Agent": UA}, timeout=15)
    closes = [c for c in r.json()["chart"]["result"][0]["indicators"]["quote"][0]["close"]
              if c is not None]
    results["GOLD"] = closes[-1] if closes else None
    print("GOLD price:", results["GOLD"])
except Exception as e:
    print("GOLD ERROR:", e)

ok = all(results.values())
print("\nRESULT:", "OK - both feeds reachable" if ok else f"PARTIAL: {results}")

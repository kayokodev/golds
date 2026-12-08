"""SQLite storage: price history, alerts, signal log (for /stats accuracy tracking)."""
import sqlite3
import time
from pathlib import Path


class Storage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ticks (
                symbol TEXT, epoch INTEGER, quote REAL,
                PRIMARY KEY (symbol, epoch)
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT, chat_id TEXT, price REAL, direction TEXT,
                triggered INTEGER DEFAULT 0, created_at INTEGER
            );
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT, direction TEXT, confidence REAL,
                price REAL, reason TEXT,
                epoch INTEGER, resolved INTEGER DEFAULT 0,
                outcome TEXT,
                votes TEXT
            );
            CREATE TABLE IF NOT EXISTS factor_attribution (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                signal_id INTEGER, factor TEXT, vote_dir TEXT,
                was_correct INTEGER,
                FOREIGN KEY (signal_id) REFERENCES signals(id)
            );
            """
        )
        conn.commit()
        conn.close()

    # ---- ticks ----
    def save_ticks(self, symbol: str, epoch: int, quote: float):
        conn = self._conn()
        conn.execute(
            "INSERT OR REPLACE INTO ticks (symbol, epoch, quote) VALUES (?,?,?)",
            (symbol, epoch, quote),
        )
        conn.commit()
        conn.close()

    def save_ticks_batch(self, rows: list[tuple[str, int, float]]):
        conn = self._conn()
        conn.executemany(
            "INSERT OR REPLACE INTO ticks (symbol, epoch, quote) VALUES (?,?,?)", rows
        )
        conn.commit()
        conn.close()

    def recent_ticks(self, symbol: str, limit: int = 500):
        conn = self._conn()
        rows = conn.execute(
            "SELECT epoch, quote FROM ticks WHERE symbol=? ORDER BY epoch DESC LIMIT ?",
            (symbol, limit),
        ).fetchall()
        conn.close()
        return [(r["epoch"], r["quote"]) for r in reversed(rows)]

    def closest_before(self, symbol: str, epoch: int):
        """Latest tick at or before the given epoch (for change computation)."""
        conn = self._conn()
        row = conn.execute(
            "SELECT epoch, quote FROM ticks WHERE symbol=? AND epoch<=? "
            "ORDER BY epoch DESC LIMIT 1",
            (symbol, epoch),
        ).fetchone()
        conn.close()
        return (row["epoch"], row["quote"]) if row else None

    def oldest_tick(self, symbol: str):
        conn = self._conn()
        row = conn.execute(
            "SELECT epoch, quote FROM ticks WHERE symbol=? ORDER BY epoch ASC LIMIT 1",
            (symbol,),
        ).fetchone()
        conn.close()
        return (row["epoch"], row["quote"]) if row else None

    # ---- alerts ----
    def add_alert(self, symbol: str, chat_id: str, price: float, direction: str = "above") -> int:
        conn = self._conn()
        cur = conn.execute(
            "INSERT INTO alerts (symbol, chat_id, price, direction, created_at) VALUES (?,?,?,?,?)",
            (symbol, chat_id, price, direction, int(time.time())),
        )
        conn.commit()
        id_ = cur.lastrowid
        conn.close()
        return id

    def active_alerts(self):
        conn = self._conn()
        rows = conn.execute("SELECT * FROM alerts WHERE triggered=0").fetchall()
        conn.close()
        return rows

    def trigger_alert(self, alert_id: int):
        conn = self._conn()
        conn.execute("UPDATE alerts SET triggered=1 WHERE id=?", (alert_id,))
        conn.commit()
        conn.close()

    # ---- signals ----
    def log_signal(self, symbol: str, direction: str, confidence: float, price: float, reason: str, epoch: int, votes: dict | None = None) -> int:
        import json
        votes_json = json.dumps(votes) if votes else None
        conn = self._conn()
        cur = conn.execute(
            "INSERT INTO signals (symbol, direction, confidence, price, reason, epoch, votes) VALUES (?,?,?,?,?,?,?)",
            (symbol, direction, confidence, price, reason, epoch, votes_json),
        )
        conn.commit()
        id_ = cur.lastrowid
        conn.close()
        return id_

    def resolve_signal(self, signal_id: int, outcome: str, direction: str = "BUY"):
        """Resolve a signal and compute per-factor attribution (which votes were right).

        direction: the signal's trade direction (BUY/SELL). Needed to correctly
        map outcome to the actual price movement direction for attribution.
        """
        import json
        conn = self._conn()
        row = conn.execute("SELECT votes FROM signals WHERE id=?", (signal_id,)).fetchone()
        conn.execute("UPDATE signals SET resolved=1, outcome=? WHERE id=?", (outcome, signal_id))
        # Compute attribution: a factor is "correct" if its vote direction
        # matches the ACTUAL price movement direction (not just the outcome).
        #   BUY win  -> price up  -> BUY votes correct
        #   BUY loss -> price down -> SELL votes correct
        #   SELL win -> price down -> SELL votes correct
        #   SELL loss -> price up  -> BUY votes correct
        if row and row["votes"]:
            try:
                votes = json.loads(row["votes"])
                if direction == "BUY":
                    price_dir = "BUY" if outcome == "win" else "SELL"
                else:
                    price_dir = "SELL" if outcome == "win" else "BUY"
                for factor, vote_dir in votes.items():
                    if vote_dir not in ("BUY", "SELL"):
                        continue  # only directional votes are attributed
                    was_correct = 1 if vote_dir == price_dir else 0
                    conn.execute(
                        "INSERT INTO factor_attribution (signal_id, factor, vote_dir, was_correct) VALUES (?,?,?,?)",
                        (signal_id, factor, vote_dir, was_correct),
                    )
            except (ValueError, TypeError):
                pass
        conn.commit()
        conn.close()

    def factor_accuracy(self, symbol: str | None = None) -> dict[str, dict]:
        """Per-factor win rate from resolved signals."""
        conn = self._conn()
        if symbol:
            rows = conn.execute(
                "SELECT a.factor, a.vote_dir, a.was_correct, a.signal_id "
                "FROM factor_attribution a "
                "JOIN signals s ON a.signal_id = s.id "
                "WHERE s.symbol=? AND s.resolved=1", (symbol,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT a.factor, a.vote_dir, a.was_correct, a.signal_id "
                "FROM factor_attribution a "
                "JOIN signals s ON a.signal_id = s.id "
                "WHERE s.resolved=1"
            ).fetchall()
        conn.close()
        stats: dict[str, dict] = {}
        for r in rows:
            f = r["factor"]
            if f not in stats:
                stats[f] = {"correct": 0, "total": 0, "votes": set()}
            stats[f]["total"] += 1
            stats[f]["correct"] += r["was_correct"]
            stats[f]["votes"].add(r["vote_dir"])
        out = {}
        for f, s in stats.items():
            out[f] = {
                "correct": s["correct"],
                "total": s["total"],
                "win_rate": round(s["correct"] / s["total"] * 100, 1) if s["total"] else 0.0,
            }
        return out

    def signal_stats(self, symbol: str | None = None):
        """Win-rate / expectancy-style stats from resolved signals."""
        conn = self._conn()
        if symbol:
            rows = conn.execute(
                "SELECT direction, confidence, outcome FROM signals WHERE symbol=? AND resolved=1", (symbol,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT direction, confidence, outcome FROM signals WHERE resolved=1").fetchall()
        conn.close()
        if not rows:
            return {"total": 0, "wins": 0, "win_rate": 0.0, "avg_confidence": 0.0}
        wins = sum(1 for r in rows if r["outcome"] == "win")
        total = len(rows)
        avg_conf = sum(r["confidence"] for r in rows) / total
        return {"total": total, "wins": wins, "win_rate": round(wins / total * 100, 1), "avg_confidence": round(avg_conf, 1)}

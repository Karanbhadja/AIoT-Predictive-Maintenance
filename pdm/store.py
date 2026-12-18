"""SQLite storage. WAL mode lets the dashboard read while the service writes."""
import sqlite3
import time

from . import config


def connect(path=None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        engine_id TEXT NOT NULL, cycle INTEGER NOT NULL, received_at REAL NOT NULL,
        predicted_rul REAL NOT NULL, true_rul REAL, status TEXT NOT NULL,
        PRIMARY KEY (engine_id, cycle))""")
    return db


def save(db, engine_id, cycle, predicted, true_rul, status):
    with db:
        db.execute("INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?,?)",
                   (engine_id, cycle, time.time(), predicted, true_rul, status))

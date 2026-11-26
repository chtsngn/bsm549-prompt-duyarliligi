"""Her model çağrısını SQLite'ta saklar: aynı istek ikinci kez gönderilmez, maliyet buradan toplanır."""
import hashlib
import json
import pathlib
import sqlite3
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DB = ROOT / "results" / "calls.sqlite"
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  key TEXT PRIMARY KEY,
  model TEXT, task TEXT, item_id TEXT, gold TEXT,
  data_lang TEXT, prompt_lang TEXT, variant TEXT, component TEXT, repeat INTEGER,
  pred TEXT, probs TEXT, confidence REAL,
  input_tokens INTEGER, output_tokens INTEGER, thought_tokens INTEGER, cost_usd REAL,
  latency_ms INTEGER, request TEXT, raw TEXT, error TEXT, created_at TEXT
);
-- Ödenen her çağrının kaydı; yeniden denemede calls satırı değişse de harcama burada kalır.
CREATE TABLE IF NOT EXISTS ledger (ts TEXT, model TEXT, key TEXT, cost_usd REAL)"""


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, check_same_thread=False, timeout=30)
    con.executescript(SCHEMA)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def make_key(model, request, repeat):
    # sort_keys kullanılmaz: seçenek sırası (criteria sözlüğünün sırası) deneyin bir değişkeni.
    blob = json.dumps(dict(model=model, request=request, repeat=repeat), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def done_keys(con):
    return {k for (k,) in con.execute("SELECT key FROM calls WHERE error IS NULL")}


COLUMNS = {"key", "model", "task", "item_id", "gold", "data_lang", "prompt_lang", "variant", "component", "repeat",
           "pred", "probs", "confidence", "input_tokens", "output_tokens", "thought_tokens", "cost_usd",
           "latency_ms", "request", "raw", "error", "created_at"}


def save(con, row):
    row = {k: v for k, v in row.items() if k in COLUMNS}  # ör. truncated_json gibi yardımcı alanlar saklanmaz
    row["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    for k in ("probs", "request", "raw"):
        if row.get(k) is not None and not isinstance(row[k], str):
            row[k] = json.dumps(row[k], ensure_ascii=False)
    cols = ",".join(row)
    with _lock:
        con.execute(f"INSERT OR REPLACE INTO calls ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))
        if row.get("cost_usd"):
            con.execute("INSERT INTO ledger VALUES (?, ?, ?, ?)", (row["created_at"], row["model"], row["key"], row["cost_usd"]))
        con.commit()


def spent(con, model_prefix):
    (total,) = con.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM ledger WHERE model LIKE ?", (model_prefix + "%",)).fetchone()
    return float(total)

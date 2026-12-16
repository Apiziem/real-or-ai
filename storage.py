import sqlite3,json,csv,io
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime,timezone

def now(): return datetime.now(timezone.utc).isoformat()
@contextmanager
def db(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path,timeout=30)
    conn.row_factory=sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn: yield conn
    finally: conn.close()

def init(path):
    with db(path) as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY, created_at TEXT, filename TEXT, ai_score REAL, verdict TEXT, duration_ms REAL, data TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS by_date ON analyses(created_at);
        CREATE INDEX IF NOT EXISTS by_verdict ON analyses(verdict);
        CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY, title TEXT, created_at TEXT, status TEXT, model TEXT, thresholds TEXT, transforms TEXT, total INTEGER, source_count INTEGER);
        CREATE TABLE IF NOT EXISTS experiment_items(id INTEGER PRIMARY KEY, experiment_id TEXT REFERENCES experiments(id) ON DELETE CASCADE, data TEXT NOT NULL);
        UPDATE experiments SET status='partial' WHERE status IN ('queued','running');
        """)
def csv_text(rows):
    if not rows: return "\ufeff"
    keys=list(dict.fromkeys(k for row in rows for k in row))
    out=io.StringIO(); w=csv.DictWriter(out,fieldnames=keys); w.writeheader()
    def safe(v):
        if isinstance(v,(dict,list)): v=json.dumps(v,ensure_ascii=False)
        if isinstance(v,str) and (v.lstrip().startswith(("=","+","-","@")) or v.startswith(("\t","\r","\n"))): return "'"+v
        return v
    for row in rows: w.writerow({k:safe(v) for k,v in row.items()})
    return "\ufeff"+out.getvalue()

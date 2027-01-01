"""Database access with a small SQLite/Postgres dialect shim.

Local POC default: SQLite (DATABASE_URL=sqlite:///./rudy.db).
Postgres remains supported (DATABASE_URL=postgresql://...) for the
optional Docker Compose setup.

Application SQL is written once with ``%s`` placeholders; for SQLite they
are translated to ``?``. Timestamps are passed in from Python so no
dialect-specific now()/interval expressions are needed in queries.
"""

import os
import sqlite3
from pathlib import Path


def database_url():
    return os.getenv("DATABASE_URL", "sqlite:///./rudy.db")


def is_sqlite(url=None):
    return (url or database_url()).startswith("sqlite:")


def _sqlite_path(url):
    # sqlite:///./rudy.db -> ./rudy.db ; sqlite:////abs/path.db -> /abs/path.db
    rest = url[len("sqlite:"):]
    if rest.startswith("////"):
        return rest[3:]
    if rest.startswith("///"):
        rest = rest[3:]
        # os.path.isabs also recognizes Windows drive paths (C:\...).
        return rest if rest.startswith((".", "/")) or os.path.isabs(rest) else f"./{rest}"
    return rest or "./rudy.db"


class _SqliteConnection:
    """Wrap sqlite3 so callers can use %s placeholders like psycopg."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, params=()):
        return self._conn.execute(sql.replace("%s", "?"), params)

    def executescript(self, sql):
        return self._conn.executescript(sql)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._conn.close()
        return False

    def close(self):
        self._conn.close()

    @property
    def raw(self):
        return self._conn


def connect():
    url = database_url()
    if is_sqlite(url):
        path = _sqlite_path(url)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        if path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL")
        return _SqliteConnection(conn)
    import psycopg
    from psycopg.rows import dict_row

    return psycopg.connect(url, autocommit=True, row_factory=dict_row)


def checkpointer(conn):
    """LangGraph checkpointer matching the configured database."""
    if is_sqlite():
        from langgraph.checkpoint.sqlite import SqliteSaver

        raw = conn.raw if isinstance(conn, _SqliteConnection) else conn
        saver = SqliteSaver(raw)
        saver.setup()
        return saver
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(conn)
    saver.setup()
    return saver


def initialize():
    sqlite = is_sqlite()
    identity = (
        "INTEGER PRIMARY KEY AUTOINCREMENT" if sqlite
        else "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY"
    )
    bigint = "INTEGER" if sqlite else "BIGINT"
    timestamp = "TEXT" if sqlite else "TIMESTAMPTZ"
    now_default = "DEFAULT CURRENT_TIMESTAMP" if sqlite else "DEFAULT now()"
    ddl = f"""
        CREATE TABLE IF NOT EXISTS users (
            id {identity},
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id {bigint} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expires_at {timestamp} NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memories (
            id {identity},
            user_id {bigint} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            content TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS skills (
            id {identity},
            user_id {bigint} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            content TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id {identity},
            user_id {bigint} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at {timestamp} NOT NULL {now_default}
        );
        CREATE TABLE IF NOT EXISTS mood_events (
            id {identity},
            user_id {bigint} NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            expression TEXT NOT NULL,
            confidence REAL NOT NULL,
            triggered INTEGER NOT NULL DEFAULT 0,
            created_at {timestamp} NOT NULL {now_default}
        );
    """
    with connect() as conn:
        if sqlite:
            conn.executescript(ddl)
        else:
            conn.execute(ddl)
        checkpointer(conn)


def record_mood_event(conn, user_id, expression, confidence, triggered):
    """Numbers only: expression label, confidence, timestamp. Never images."""
    conn.execute(
        "INSERT INTO mood_events (user_id, expression, confidence, triggered) "
        "VALUES (%s, %s, %s, %s)",
        (user_id, expression, float(confidence), 1 if triggered else 0),
    )


def recent_mood_summary(conn, user_id, limit=200):
    rows = conn.execute(
        "SELECT expression, confidence, triggered, created_at FROM mood_events "
        "WHERE user_id = %s ORDER BY id DESC LIMIT %s",
        (user_id, limit),
    ).fetchall()
    if not rows:
        return ""
    counts = {}
    triggered = []
    for row in rows:
        counts[row["expression"]] = counts.get(row["expression"], 0) + 1
        if row["triggered"]:
            triggered.append(f"{row['expression']} at {row['created_at']}")
    top = ", ".join(
        f"{name} x{count}"
        for name, count in sorted(counts.items(), key=lambda item: -item[1])[:5]
    )
    summary = f"Recent expression observations (newest {len(rows)}): {top}."
    if triggered:
        summary += " Past check-in triggers: " + "; ".join(triggered[:5]) + "."
    return summary

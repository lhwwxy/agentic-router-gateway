"""SQLite-backed flywheel persistence with one-time JSON/JSONL migration."""

import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

MAX_LOG_MB = 10
MIGRATION_KEY = "legacy_json_migrated"


def default_home():
    env = os.environ.get("AGENTIC_ROUTER_HOME")
    if env:
        return env
    return os.path.join(os.path.expanduser("~"), ".agentic-router")


class Store:
    def __init__(self, home=None):
        self.home = Path(home or default_home())
        try:
            mb = float(os.environ.get("AGENTIC_ROUTER_MAX_LOG_MB", "") or MAX_LOG_MB)
        except ValueError:
            mb = MAX_LOG_MB
        self.max_log_bytes = max(mb, 1.0) * 1024 * 1024
        self.home.mkdir(parents=True, exist_ok=True)
        self.database_path = self.home / "router.sqlite3"
        self._initialize()

    def _connect(self):
        conn = sqlite3.connect(self.database_path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.execute("PRAGMA synchronous = FULL")
        return conn

    def _initialize(self):
        with closing(self._connect()) as conn:
            self._enable_wal(conn)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS state "
                "(singleton INTEGER PRIMARY KEY CHECK (singleton = 1), payload TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS logs "
                "(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
                "payload TEXT NOT NULL, size INTEGER NOT NULL)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS logs_name_id ON logs(name, id)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS metadata "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute("BEGIN IMMEDIATE")
            migrated = conn.execute(
                "SELECT 1 FROM metadata WHERE key = ?", (MIGRATION_KEY,)
            ).fetchone()
            if not migrated:
                self._migrate_legacy(conn)
                conn.execute(
                    "INSERT INTO metadata(key, value) VALUES(?, '1')",
                    (MIGRATION_KEY,),
                )
            conn.commit()

    @staticmethod
    def _enable_wal(conn):
        deadline = time.monotonic() + 30
        while True:
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                if mode.lower() != "wal":
                    conn.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError as exc:
                if ("locked" not in str(exc).lower()
                        and "busy" not in str(exc).lower()) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

    def _migrate_legacy(self, conn):
        state_path = self.home / "state.json"
        if state_path.exists():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot migrate legacy state file {state_path}: {exc}") from exc
            if not isinstance(state, dict) or "ucb" not in state:
                raise RuntimeError(f"Cannot migrate invalid legacy state file {state_path}")
            conn.execute(
                "INSERT INTO state(singleton, payload) VALUES(1, ?)",
                (json.dumps(state, ensure_ascii=False),),
            )

        for name in ("decisions.jsonl", "rewards.jsonl"):
            for legacy_name in (name + ".1", name):
                path = self.home / legacy_name
                if not path.exists():
                    continue
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                except OSError as exc:
                    raise RuntimeError(f"Cannot migrate legacy log {path}: {exc}") from exc
                for line_number, line in enumerate(lines, start=1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Cannot migrate invalid JSON at {path}:{line_number}: {exc}"
                        ) from exc
                    self._insert_log(conn, legacy_name, item)

    @staticmethod
    def _insert_log(conn, name, obj):
        payload = json.dumps(obj, ensure_ascii=False)
        conn.execute(
            "INSERT INTO logs(name, payload, size) VALUES(?, ?, ?)",
            (name, payload, len((payload + "\n").encode("utf-8"))),
        )

    def load_state(self):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload FROM state WHERE singleton = 1"
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_state(self, state):
        payload = json.dumps(state, ensure_ascii=False)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO state(singleton, payload) VALUES(1, ?) "
                "ON CONFLICT(singleton) DO UPDATE SET payload = excluded.payload",
                (payload,),
            )
            conn.commit()

    def update_state(self, update, initial_state=None):
        """Atomically mutate the latest state and append its logs."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload FROM state WHERE singleton = 1"
            ).fetchone()
            state = json.loads(row[0]) if row else initial_state
            if state is None:
                raise RuntimeError("No flywheel state is available")
            result, logs = update(state)
            payload = json.dumps(state, ensure_ascii=False)
            conn.execute(
                "INSERT INTO state(singleton, payload) VALUES(1, ?) "
                "ON CONFLICT(singleton) DO UPDATE SET payload = excluded.payload",
                (payload,),
            )
            for name, item in logs:
                self._append_log(conn, name, item)
            conn.commit()
        return state, result

    def _append_log(self, conn, name, obj):
        payload = json.dumps(obj, ensure_ascii=False)
        size = len((payload + "\n").encode("utf-8"))
        current_size = conn.execute(
            "SELECT COALESCE(SUM(size), 0) FROM logs WHERE name = ?", (name,)
        ).fetchone()[0]
        if current_size and current_size + size > self.max_log_bytes:
            archive = name + ".1"
            conn.execute("DELETE FROM logs WHERE name = ?", (archive,))
            conn.execute("UPDATE logs SET name = ? WHERE name = ?", (archive, name))
        conn.execute(
            "INSERT INTO logs(name, payload, size) VALUES(?, ?, ?)",
            (name, payload, size),
        )

    def append_jsonl(self, name, obj):
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._append_log(conn, name, obj)
            conn.commit()

    def load_jsonl(self, name):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT payload FROM logs WHERE name = ? ORDER BY id", (name,)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def policy_path(self):
        return self.home / "policy.json"

    def _atomic_write(self, path, content):
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(str(tmp), str(path))

    def load_policy(self):
        try:
            if not self.policy_path().exists():
                return {}
            return json.loads(self.policy_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def save_policy(self, policy):
        self._atomic_write(
            self.policy_path(), json.dumps(policy, ensure_ascii=False, indent=2)
        )

"""Local conversation index and read-only access to Harness run artifacts."""

import json
import re
import sqlite3
import time
import uuid
from contextlib import closing


class AgentHistory:
    """The console serializes index access; each worker owns its own Harness event writer."""

    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.host_lock = (self.root / 'console.lock').open('a+b')
        try:
            self._lock_host()
        except OSError:
            self.host_lock.close()
            raise ValueError('本机已有 Agent 控制台使用这份会话记录') from None
        self.db = sqlite3.connect(self.root / 'sessions.sqlite3', check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, devices TEXT NOT NULL, title TEXT NOT NULL, updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
                request_id TEXT NOT NULL, device TEXT NOT NULL, instruction TEXT NOT NULL,
                resolved TEXT, subjects TEXT, status TEXT NOT NULL, error TEXT, intent TEXT,
                acquired INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL, vision_mode TEXT,
                UNIQUE (session_id, request_id)
            );
            CREATE INDEX IF NOT EXISTS runs_by_session ON runs (session_id, created);
            CREATE TABLE IF NOT EXISTS batches (
                session_id TEXT NOT NULL REFERENCES sessions(id), request_id TEXT NOT NULL,
                instructions TEXT NOT NULL, runs TEXT NOT NULL,
                PRIMARY KEY (session_id, request_id)
            );
            """)
        with self.db:
            # Historical runs predate the selector. Leave their actual mode unknown.
            if 'vision_mode' not in {row['name'] for row in self.db.execute('PRAGMA table_info(runs)')}:
                self.db.execute('ALTER TABLE runs ADD COLUMN vision_mode TEXT')
            if 'native_task' not in {row['name'] for row in self.db.execute('PRAGMA table_info(runs)')}:
                self.db.execute('ALTER TABLE runs ADD COLUMN native_task TEXT')
            self.db.execute("""UPDATE runs SET status = 'unverified', intent = COALESCE(intent, 'stop'),
                               error = '控制台已重启，等待真机状态确认'
                               WHERE acquired = 1 AND native_task IS NULL""")
            self.db.execute("""UPDATE runs SET status = 'running',
                               error = '正在重新观察机载自主任务'
                               WHERE acquired = 1 AND native_task IS NOT NULL AND intent IS NULL""")
            self.db.execute("""UPDATE runs SET status = 'cancelled', error = '控制台在预检期间重启'
                               WHERE acquired = 0 AND status IN ('preflight', 'stopping', 'landing')""")

    def _lock_host(self):
        import os

        self.host_lock.seek(0)
        if os.name == 'nt':
            import msvcrt

            msvcrt.locking(self.host_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.host_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def close(self):
        self.db.close()
        self.host_lock.close()

    @staticmethod
    def session_view(row):
        return {**dict(row), 'devices': json.loads(row['devices'])}

    def sessions(self):
        rows = self.db.execute('SELECT * FROM sessions ORDER BY updated DESC')
        return [self.session_view(row) for row in rows]

    def session(self, session_id):
        row = self.db.execute('SELECT * FROM sessions WHERE id = ?', (session_id,)).fetchone()
        if row is None:
            raise ValueError('找不到会话')
        return self.session_view(row)

    def create_session(self, devices):
        session_id = uuid.uuid4().hex
        with self.db:
            self.db.execute(
                'INSERT INTO sessions VALUES (?, ?, ?, ?)',
                (session_id, json.dumps(devices), '新会话', time.time()),
            )
        return self.session(session_id)

    @staticmethod
    def run_view(row):
        run = dict(row)
        run.pop('request_id')
        run.pop('subjects')
        return run

    def runs(self, session_id):
        rows = self.db.execute('SELECT * FROM runs WHERE session_id = ? ORDER BY created', (session_id,))
        return [self.run_view(row) for row in rows]

    def run(self, run_id):
        row = self.db.execute('SELECT * FROM runs WHERE id = ?', (run_id,)).fetchone()
        if row is None:
            raise ValueError('找不到任务')
        return self.run_view(row)

    def existing(self, session_id, request_id):
        row = self.db.execute(
            'SELECT * FROM runs WHERE session_id = ? AND request_id = ?', (session_id, request_id)
        ).fetchone()
        return self.run_view(row) if row is not None else None

    def batch(self, session_id, request_id):
        row = self.db.execute(
            'SELECT instructions, runs FROM batches WHERE session_id=? AND request_id=?',
            (session_id, request_id),
        ).fetchone()
        return (json.loads(row['instructions']), json.loads(row['runs'])) if row else None

    def save_batch(self, session_id, request_id, instructions, runs):
        with self.db:
            self.db.execute(
                'INSERT INTO batches VALUES (?, ?, ?, ?)',
                (session_id, request_id, json.dumps(instructions), json.dumps(runs)),
            )

    def add_run(self, session_id, request_id, device, instruction, vision_mode=None):
        run_id, now = uuid.uuid4().hex, time.time()
        with self.db:
            self.db.execute(
                """INSERT INTO runs (id, session_id, request_id, device, instruction, status, created, vision_mode)
                   VALUES (?, ?, ?, ?, ?, 'preflight', ?, ?)""",
                (run_id, session_id, request_id, device, instruction, now, vision_mode),
            )
            self.db.execute(
                """UPDATE sessions SET title = CASE WHEN title = '新会话' THEN ? ELSE title END,
                   updated = ? WHERE id = ?""",
                (instruction[:36], now, session_id),
            )
        return self.run(run_id)

    def actives(self, device=None):
        rows = self.db.execute(
            """SELECT * FROM runs WHERE acquired = 1 OR status IN ('preflight', 'stopping', 'landing')
               ORDER BY acquired DESC, created DESC"""
        ).fetchall()
        return [self.run_view(row) for row in rows if device is None or row['device'] == device]

    def active(self, device=None):
        """Keep the original single-run view for older console clients."""
        return next(iter(self.actives(device)), None)

    def update(self, run_id, **values):
        fields = ', '.join(f'{field} = ?' for field in values)
        with self.db:
            self.db.execute(f'UPDATE runs SET {fields} WHERE id = ?', (*values.values(), run_id))

    def latest_subjects(self, session_id, device=None):
        row = self.db.execute(
            """SELECT subjects FROM runs WHERE session_id = ? AND subjects IS NOT NULL
               AND status IN ('completed', 'found', 'not_found', 'inconclusive')
               AND (? IS NULL OR device = ?)
               ORDER BY created DESC LIMIT 1""",
            (session_id, device, device),
        ).fetchone()
        return json.loads(row['subjects']) if row else []

    def directory(self, run_id):
        return self.root / 'runs' / run_id

    def events(self, run_id, after):
        database = self.directory(run_id) / 'events.sqlite3'
        if not database.is_file():
            return []
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute(
                """SELECT seq, device, revision, timestamp, kind, payload FROM events
                   WHERE seq > ? ORDER BY seq LIMIT 100""",
                (after,),
            ).fetchall()
        return [
            dict(seq=seq, device=device, revision=rev, timestamp=stamp, event=kind, data=json.loads(payload))
            for seq, device, rev, stamp, kind, payload in rows
        ]

    def append_event(self, run, kind, **data):
        database = self.directory(run['id']) / 'events.sqlite3'
        if database.is_file():
            with closing(sqlite3.connect(database.as_uri() + '?mode=rw', uri=True, timeout=1)) as db, db:
                db.execute(
                    'INSERT INTO events (device, revision, timestamp, kind, payload) VALUES (?, ?, ?, ?, ?)',
                    (run['device'], 1, time.time(), kind, json.dumps(data, ensure_ascii=False)),
                )

    def image(self, run_id, image_id):
        if not re.fullmatch('[0-9a-f]{64}', image_id):
            raise ValueError('无效的取证图片编号')
        return (self.directory(run_id) / 'observations' / f'{image_id}.jpg').read_bytes()

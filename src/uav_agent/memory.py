from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import time
from pathlib import Path

from .robot import Observation


class MissionMemory:
    """Append-only event history and local evidence for a single mission run."""

    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.db = sqlite3.connect(directory / 'events.sqlite3')
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY, device TEXT NOT NULL, revision INTEGER NOT NULL,
            timestamp REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)""")
        self.db.execute('CREATE INDEX IF NOT EXISTS device_event ON events (device, seq)')
        self.db.execute("""CREATE TABLE IF NOT EXISTS semantic_sightings (
            device TEXT NOT NULL, epoch INTEGER NOT NULL, target TEXT NOT NULL, image TEXT NOT NULL,
            timestamp REAL NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (device, epoch, target, image))""")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def record(self, device: str, revision: int, kind: str, **payload) -> int:
        with self.db:
            row = self.db.execute(
                'INSERT INTO events (device, revision, timestamp, kind, payload) VALUES (?, ?, ?, ?, ?)',
                (
                    device,
                    revision,
                    time.time(),
                    kind,
                    json.dumps(payload, ensure_ascii=False, allow_nan=False),
                ),
            )
        return row.lastrowid

    def context(self, device: str, limit: int = 8) -> dict:
        rows = self.db.execute(
            'SELECT seq, revision, kind, payload FROM events WHERE device=? ORDER BY seq DESC LIMIT ?',
            (device, limit),
        ).fetchall()
        return {
            'through_seq': rows[0][0] if rows else 0,
            'recent': [
                dict(seq=seq, revision=revision, event=kind, data=json.loads(data))
                for seq, revision, kind, data in reversed(rows)
            ],
        }

    def store_image(self, observation: Observation) -> str:
        id_ = hashlib.sha256(observation.jpeg).hexdigest()
        images = self.directory / 'observations'
        images.mkdir(exist_ok=True)
        path = images / (id_ + '.jpg')
        if not path.exists():
            path.write_bytes(observation.jpeg)
        return id_

    def save_photo(self, index: int, subject: str, image_id: str) -> str:
        name = re.sub(r'[^\w-]+', '_', subject).strip('_')[:60] or 'subject'
        path = Path('photos') / f'{index + 1:02d}_{name}.jpg'
        (self.directory / path.parent).mkdir(exist_ok=True)
        shutil.copyfile(self.directory / 'observations' / f'{image_id}.jpg', self.directory / path)
        return path.as_posix()

    def load_image(self, image_id: str) -> bytes:
        return (self.directory / 'observations' / f'{image_id}.jpg').read_bytes()

    def remember_sighting(self, device: str, epoch: int, target: str, sighting: dict) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO semantic_sightings VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(device, epoch, target, image) DO UPDATE SET timestamp=excluded.timestamp, payload=excluded.payload
                WHERE COALESCE(json_extract(excluded.payload, '$.confirmed'), 1)
                    >= COALESCE(json_extract(semantic_sightings.payload, '$.confirmed'), 1)""",
                (
                    device,
                    epoch,
                    target,
                    sighting['image'],
                    sighting['observed_at_s'],
                    json.dumps(sighting, ensure_ascii=False, allow_nan=False),
                ),
            )

    def semantic_sightings(
        self,
        device: str,
        epoch: int | None,
        target: str | None = None,
        *,
        limit: int = 12,
        confirmed_only: bool = True,
    ) -> list[dict]:
        if epoch is None:
            return []
        condition = 'device=? AND epoch=?'
        params = [device, epoch]
        if target is not None:
            condition += ' AND target=?'
            params.append(target)
        confirmed = "COALESCE(json_extract(payload, '$.confirmed'), 1)"
        if confirmed_only:
            condition += f' AND {confirmed} = 1'
        rows = self.db.execute(
            f"""SELECT payload FROM semantic_sightings WHERE {condition}
            ORDER BY {confirmed} DESC, COALESCE(json_extract(payload, '$.score'), 0) DESC, timestamp DESC LIMIT ?""",
            (*params, limit),
        )
        return [json.loads(row[0]) for row in rows]

    def observation_frames(self, device: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT payload FROM events WHERE device=? AND kind='observation' ORDER BY seq", (device,)
        )
        return [json.loads(row[0]) for row in rows]

    def latest_observation(self, device: str, waypoint: str, target: str) -> dict | None:
        row = self.db.execute(
            """SELECT payload FROM events WHERE device=? AND kind='observation'
            AND json_extract(payload, '$.waypoint')=? AND json_extract(payload, '$.target')=?
            ORDER BY seq DESC LIMIT 1""",
            (device, waypoint, target),
        ).fetchone()
        return json.loads(row[0]) if row else None

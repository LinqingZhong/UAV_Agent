"""Episode recording for review videos (airsim_run mission --record): camera frames, pose, the planner's goal and
path, and the LiDAR occupancy slice at flight height, written next to the agent's memory as rec/frames.jsonl.

The recorder takes its own camera frames from the benchmark observation (it never touches the frames the agent asked
for), every `period_s`; render them with `python -m uav_agent.airsim_video ROUND_MEMORY_DIR`.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


class Recorder:
    def __init__(self, directory: Path, period_s: float = 0.4, map_period_s: float = 2.0, band=(0.15, 2.2)):
        self.dir = Path(directory)
        (self.dir / 'frames').mkdir(parents=True, exist_ok=True)
        (self.dir / 'maps').mkdir(exist_ok=True)
        self.period, self.map_period, self.band = period_s, map_period_s, band
        self.last_image = self.last_map = self.last_line = 0.0
        self.count = 0
        self.seen_events = 0
        self.log = (self.dir / 'frames.jsonl').open('a')
        self.meta_written = False

    def due(self) -> bool:
        return time.time() - self.last_image >= self.period

    def tick(self, world) -> None:
        now = time.time()
        v = world.vehicles[0]
        if world.floor_ned is None or now - self.last_line < 0.2:
            return
        st = world.state_of(v)
        rec = {
            't': round(now, 3),
            'sim_s': round(world.obs.time_s, 2),
            'pose': [round(c, 3) for c in world.to_harness(st['position'])],
            'heading': round(world.heading(st['orientation_xyzw']), 4),
            'pitch_deg': round(world.pitch_deg[v], 1),
            'phase': world.phase[v],
            'velocity': [round(c, 2) for c in (st.get('velocity') or [0, 0, 0])],
        }
        new = world.events[self.seen_events :]
        self.seen_events = len(world.events)
        flight = [e['what'] for e in new if e['what'] in ('replan', 'brake', 'stuck_replan', 'no_path')]
        if flight:
            rec['flight_events'] = flight
        nav = world.nav.get(v)
        if nav is not None:
            rec.update(
                goal=[round(c, 2) for c in nav.goal],
                nav_state=nav.state,
                path=[[round(c, 2) for c in q[:2]] for q in (nav.path or [])],
            )
        images = world.obs.vehicles[v].get('images') or {}
        if images:
            raw = next(iter(images.values()))
            with Image.open(io.BytesIO(raw['data'])) as pil:
                frame = pil.convert('RGB').resize((640, 360))
            name = f'{self.count:05d}.jpg'
            frame.save(self.dir / 'frames' / name, quality=85)
            rec['image'] = name
            self.count += 1
            self.last_image = now
        if world.map is not None and now - self.last_map >= self.map_period:
            occupied, seen = world.map.blocked_2d(*self.band)
            name = f'{int(now * 1000)}.npz'
            np.savez_compressed(
                self.dir / 'maps' / name,
                occupied=np.packbits(occupied),
                seen=np.packbits(seen),
                shape=np.array(occupied.shape),
            )
            rec['map'] = name
            self.last_map = now
            if not self.meta_written:
                (self.dir / 'map_meta.json').write_text(
                    json.dumps(
                        {'origin': world.map.origin.tolist(), 'cell': world.map.cell, 'band_m': self.band}
                    )
                )
                self.meta_written = True
        self.log.write(json.dumps(rec) + '\n')
        self.log.flush()
        self.last_line = now

    def close(self) -> None:
        self.log.close()

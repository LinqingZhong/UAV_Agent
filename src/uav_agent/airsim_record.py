"""Episode recording for review videos (airsim_run mission/encircle --record): camera frames, pose, the planner's goal
and path per vehicle, the LiDAR occupancy slice at flight height and, for team skills, the team state
(world.team: target track, slots, formation checks), written as rec/frames.jsonl.

Camera frames: with the benchmark observation as the camera source (search), the recorder takes its own frames from
the observation every `period_s`, never the ones the agent asked for. With direct camera requests (encirclement) it
only keeps the frames the team already fetched: an extra image request stalls the simulator loop and would break the
formation hold. Render with `python -m uav_agent.airsim_video ROUND_MEMORY_DIR` (search) or
`python -m uav_agent.airsim_team_video REC_DIR` (encirclement).
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

FLIGHT_EVENTS = ('replan', 'brake', 'stuck_replan', 'no_path', 'peer_brake')


class Recorder:
    def __init__(self, directory: Path, period_s: float = 0.4, map_period_s: float = 2.0, band=(0.15, 2.2)):
        self.dir = Path(directory)
        (self.dir / 'frames').mkdir(parents=True, exist_ok=True)
        (self.dir / 'maps').mkdir(exist_ok=True)
        self.period, self.map_period, self.band = period_s, map_period_s, band
        self.last_image = self.last_map = self.last_line = 0.0
        self.count = 0
        self.seen_events = 0
        self.seen_team_events = 0
        self.saved_stamp: dict[str, float] = {}
        self.log = (self.dir / 'frames.jsonl').open('a')
        self.meta_written = False

    def due(self) -> bool:
        """The world loop asks the observation for images on our behalf (observation camera source only)."""
        return time.time() - self.last_image >= self.period

    def _vehicle(self, world, v) -> dict:
        st = world.state_of(v)
        rec = {'pose': [round(c, 3) for c in world.to_harness(st['position'])],
               'heading': round(world.heading(st['orientation_xyzw']), 4), 'pitch_deg': round(world.pitch_deg[v], 1),
               'phase': world.phase[v], 'velocity': [round(c, 2) for c in (st.get('velocity') or [0, 0, 0])]}
        nav = world.nav.get(v)
        if nav is not None:
            rec.update(goal=[round(c, 2) for c in nav.goal], nav_state=nav.state, replans=nav.replans,
                       path=[[round(c, 2) for c in q[:2]] for q in (nav.path or [])])
        return rec

    def _save(self, jpeg_or_pil, size=(640, 360)) -> str:
        if isinstance(jpeg_or_pil, (bytes, bytearray)):
            with Image.open(io.BytesIO(jpeg_or_pil)) as pil:
                frame = pil.convert('RGB').resize(size)
        else:
            frame = jpeg_or_pil.convert('RGB').resize(size)
        name = f'{self.count:05d}.jpg'
        frame.save(self.dir / 'frames' / name, quality=85)
        self.count += 1
        return name

    def tick(self, world) -> None:
        now = time.time()
        if world.floor_ned is None or now - self.last_line < 0.2:
            return
        first = world.vehicles[0]
        vehicles = {v: self._vehicle(world, v) for v in world.vehicles}
        for r in getattr(world, 'rovers', {}):
            x, y, z, h = world.rover_pose(r)
            nav = world.rover_nav.get(r)
            vehicles[r] = {'pose': [round(x, 3), round(y, 3), round(z, 3)], 'heading': round(h, 4), 'rover': True,
                           'velocity': [round(c, 2) for c in (world.state_of(r).get('velocity') or [0, 0, 0])],
                           'phase': 'ground'}
            if nav is not None:
                vehicles[r].update(goal=[round(c, 2) for c in nav.goal], nav_state=nav.state, nav_error=nav.error,
                                   path=[[round(c, 2) for c in q[:2]] for q in (nav.path or [])], fails=nav.fails)
        rec = {'t': round(now, 3), 'sim_s': round(world.obs.time_s, 2), 'vehicles': vehicles}
        rec.update(vehicles[first])                         # single-vehicle keys (search renderer)
        new = world.events[self.seen_events:]
        self.seen_events = len(world.events)
        flight = [e['what'] for e in new if e['what'] in FLIGHT_EVENTS]
        if flight:
            rec['flight_events'] = flight
            rec['flight_events_by'] = [[e.get('v'), e['what']] for e in new if e['what'] in FLIGHT_EVENTS]
        images = {}
        if world.camera_source == 'direct':
            for v in vehicles:
                frame = world.last_frames.get(v)
                if frame and frame[0] != self.saved_stamp.get(v):
                    self.saved_stamp[v] = frame[0]
                    images[v] = {'file': self._save(frame[1]), 'stamp': frame[0]}
        else:
            observed = world.obs.vehicles[first].get('images') or {}
            if observed:
                with Image.open(io.BytesIO(next(iter(observed.values()))['data'])) as pil:
                    rec['image'] = self._save(pil)
                images[first] = {'file': rec['image'], 'stamp': now}
                self.last_image = now
        if images:
            rec['images'] = images
        team = getattr(world, 'team', None)
        if team:
            rec['team'] = team
            events = getattr(world, 'team_events', [])
            new_events = [e for e in events[self.seen_team_events:] if e.get('what') != 'tick']
            self.seen_team_events = len(events)
            if new_events:
                rec['team_events'] = new_events
        if world.map is not None and now - self.last_map >= self.map_period:
            occupied, seen = world.map.blocked_2d(*self.band)
            name = f'{int(now * 1000)}.npz'
            np.savez_compressed(self.dir / 'maps' / name, occupied=np.packbits(occupied), seen=np.packbits(seen),
                                shape=np.array(occupied.shape))
            rec['map'] = name
            self.last_map = now
            if not self.meta_written:
                (self.dir / 'map_meta.json').write_text(json.dumps({'origin': world.map.origin.tolist(),
                                                                    'cell': world.map.cell, 'band_m': self.band,
                                                                    'vehicles': world.vehicles}))
                self.meta_written = True
        self.log.write(json.dumps(rec, default=float) + '\n')
        self.log.flush()
        self.last_line = now

    def close(self) -> None:
        self.log.close()

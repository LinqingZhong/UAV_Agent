"""Three-robot capture of a fixed sign (WRP owl_sign_encirclement): two drones on opposite sides of the sign and a
ground robot, all 1.5-2.5 m from it, each seeing the sign face in its own front camera, held together for 3 s.

Built on the encirclement team skill (encircle.py), on the SDK robot contract:
  1. cloud: read the task -> radius / angle / height bands, hold time, detector queries for the sign
  2. drones take off; the whole room is mapped first by both drones (TeamMapper, shared LiDAR map) while all three
     cameras look for the sign; local OCR checks the requested inscription in the candidate crop
  3. the sign's position: rays through the detection boxes, crossed between any two robots (or one ray against the
     LiDAR map / the sign's height plane); fixed target, so all fixes are kept and the median is used
  4. the sign's facing: a flat board's apparent width times distance is proportional to |cos| of the view angle off
     its normal. Every drone view of the sign (while mapping and while probing axes 30 degrees apart) is one sample;
     the normal is fitted to all of them (the print is on both faces, so the two drones face opposite faces)
  5. formation: drones on that axis, the ground robot on one face side about 35 degrees off the axis, facing the sign
     (it cannot turn in place: the backend plans its path and finishes with a K-turn if needed)
  6. hold: once every robot is in its band and sees the sign, stop requesting camera frames for the hold time
"""
from __future__ import annotations

import asyncio
import io
import math
import time

import numpy as np
from PIL import Image

from .encircle import EncircleTeam, MarkerTracker


class RoverPort:
    """SDK-contract view of a benchmark ground robot (state, camera, goal) for the team skill."""

    def __init__(self, world, name: str):
        self.world, self.v = world, name

    async def state(self) -> dict:
        x, y, z, h = self.world.rover_pose(self.v)
        nav = self.world.rover_nav.get(self.v)
        return {'position': [x, y, z], 'heading': h, 'gimbal_pitch': 0.0, 'airborne': False,
                'navigation': {'state': nav.state, 'error': nav.error} if nav else {}}

    async def camera(self):
        return await asyncio.to_thread(self.world.rover_frame, self.v)

    async def goal(self, position, yaw=None, *, turn_only: bool = False) -> dict:
        from .airsim_robot import RoverNav
        nav = self.world.rover_nav.get(self.v)
        if nav is None or math.dist(nav.goal, position[:2]) > 0.25 or nav.state == 'failed' \
                or (yaw is not None and (nav.yaw is None or abs(math.remainder(nav.yaw - yaw, math.tau)) > 0.2)):
            self.world.rover_nav[self.v] = RoverNav(goal=(float(position[0]), float(position[1])), yaw=yaw)
        return {'goal': list(position[:2])}

    async def local_map(self) -> dict:
        return {'status': 'unavailable'}


class SignTracker(MarkerTracker):
    """Fixed target: keep every fix (no 3-s window, no motion model); the estimate is the running median."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.default_marker_z = 1.0                        # a sign's middle, until two views measure it
        self.fixes: list[tuple[float, float]] = []

    def locate_box(self, v, box, image_size, meta, pitch_rad, ranger=None):
        found = super().locate_box(v, box, image_size, meta, pitch_rad, ranger)
        if found is not None:
            self.fixes.append(found)
            self.fixes = self.fixes[-200:]
        return found

    def estimate(self, ahead_s: float = 0.0):
        if not self.fixes:
            return None
        pts = np.array(self.fixes[-60:])
        med = np.median(pts, axis=0)
        return (float(med[0]), float(med[1])), (0.0, 0.0)


class SignCaptureTeam(EncircleTeam):
    def __init__(self, world, drones: dict, rovers: dict, params: dict, log, *, required_text='', read_text=None,
                 **kwargs):
        super().__init__(world, drones, params, log, **kwargs)
        self.required_text, self.read_text = required_text, read_text
        self.sign_checked = {}
        self.tracker = SignTracker(kwargs.get('fov_deg', 85.0), kwargs.get('camera_offset_m', 0.0))
        self.rovers = rovers
        self.observers = {**drones, **rovers}
        self.boxes: dict[str, tuple[float, tuple, float]] = {}    # robot -> (time, box, image width px)
        self.axis_angle: float | None = None
        self.facing_samples: list[tuple[float, float]] = []      # (bearing sign->drone, width x distance)
        self.rover_slot = None
        self._rover_failed: list = []
        self._unreadable_since: float | None = None
        self._air_unreadable_since: float | None = None
        self._failed_reading_axes: list[float] = []

    # ------------------------------------------------------------------ perception
    async def _look(self) -> None:
        ranger = await self._map_ranger()
        names = list(self.observers)
        frames = await asyncio.gather(*(self._frame_of(v) for v in names))
        got = [(v, f) for v, f in zip(names, frames) if f]
        if not got:
            return
        if hasattr(self.detector, 'recognize_image'):
            found = [await self._local_sign_box(name, frame[0]) for name, frame in got]
        else:
            batches = await asyncio.to_thread(self.detector.detect_batch, [frame[0] for _, frame in got])
            found = [boxes[0][1] if boxes else None for boxes in batches]
        for (v, (jpeg, meta)), box in zip(got, found):
            size = Image.open(io.BytesIO(jpeg)).size
            if box is not None and not self.confirmed:
                box = await self._confirm(v, jpeg, box)
            if box is not None:
                self.boxes[v] = (time.time(), box, size[0])
                est = self.tracker.estimate()
                x1, y1, x2, y2 = box
                if v in self.names and est is not None and min(x1, y1) > 0.01 and max(x2, y2) < 0.99:
                    p = meta['capture_pose']['position']
                    d = math.dist(p[:2], est[0])
                    if 0.8 < d < 8.0:
                        self.facing_samples.append((math.atan2(p[1] - est[0][1], p[0] - est[0][0]), (x2 - x1) * d))
                        self.facing_samples = self.facing_samples[-600:]
            pitch = (await self.observers[v].state())['gimbal_pitch']
            self.tracker.locate_box(v, box, size, meta, pitch, ranger)

    async def _local_sign_box(self, name, jpeg):
        target = self.p['target']
        candidates = await self.detector.detect_image(target, jpeg)
        if not candidates:
            self.sign_checked.pop(name, None)
            return None
        candidate = candidates[0]
        last = self.sign_checked.get(name)
        if last is None or time.monotonic() - last[0] > 1.5 or not candidate.overlaps(last[1]):
            result = await self.detector.recognize_image(target, jpeg, required_text=self.required_text,
                                                         read_text=self.read_text, candidates=candidates)
            self.log({'what': 'sign_identity_checked', 'v': name, 'match': result.confirmed, 'detail': result.detail})
            if not result.confirmed:
                self.sign_checked.pop(name, None)
                return None
            candidate = next(item for item in candidates if item.box == result.box)
            self.sign_checked[name] = time.monotonic(), candidate
        return tuple(value / 1000 for value in candidate.box)

    async def _frame_of(self, v):
        try:
            return await self.observers[v].camera()
        except Exception:                                   # noqa: BLE001
            return None

    def _sees(self, v, within_s: float = 1.5) -> float:
        """Width in pixels of this robot's latest box of the sign (0 if not seen recently or cut by the frame)."""
        item = self.boxes.get(v)
        if not item or time.time() - item[0] > within_s:
            return 0.0
        _, (x1, y1, x2, y2), width = item
        if min(x1, y1) < 0.01 or max(x2, y2) > 0.99:
            return 0.0
        return (x2 - x1) * width

    # ------------------------------------------------------------------ run
    async def run(self, deadline_s: float) -> dict:
        t_end = self._sim_deadline(deadline_s)
        height = sum(self.p['height_m']) / 2
        for robot in self.robots.values():
            await robot.command('takeoff', height_m=height)
        while any(self.world.phase[v] != 'airborne' for v in self.names) and self.world.now_sim() < t_end:
            await asyncio.sleep(0.1)
        self.log({'what': 'airborne', 'height_m': height})
        await self._map_room(height, t_end, deadline_s)
        turn = {v: 0 for v in self.names}
        while self.world.now_sim() < t_end and self.tracker.estimate() is None and not self.world.done:   # search
            self._publish('search', None)
            await self._look()
            for v in self.names:
                st = await self.robots[v].state()
                nav = st['navigation']
                if nav and nav.get('state') not in ('arrived', 'failed', 'cancelled'):
                    continue
                if turn[v] < 6:
                    turn[v] += 1
                    await self.robots[v].goal(st['position'], st['heading'] + math.radians(60), turn_only=True)
                else:
                    turn[v] = 0
                    await self._search_move(v, st, height)
            await asyncio.sleep(0.2)
        est = self.tracker.estimate()
        if est is None:
            return {'phase': 'search', 'fixes': 0}
        self.log({'what': 'target_found', 'xy': [round(c, 2) for c in est[0]], 'fixes': len(self.tracker.fixes)})
        await self._find_facing(height, t_end, deadline_s)
        while self.world.now_sim() < t_end and not self.world.done:
            if self.world.now_sim() < self.world.blind_until:
                self._publish('hold', self.tracker.estimate())
                await asyncio.sleep(0.15)
                continue
            await self._look()
            est = self.tracker.estimate()
            await self._formation_step(est, height)
            self._publish('encircle', est)
            await asyncio.sleep(0.1)
        return {'phase': 'hold', 'fixes': len(self.tracker.fixes), 'axis_deg': None if self.axis_angle is None
                else round(math.degrees(self.axis_angle), 1)}

    def _drone_slots(self, centre, angle, r, *, spread_deg=(0, 10, -10, 20, -20), radii=None):
        """Opposite slots on the axis through the sign, nudged (axis +-20 degrees, radius 1.8-2.2 m) until both are
        reachable on the LiDAR map; each drone takes the nearer slot of the pair."""
        height = sum(self.p['height_m']) / 2
        blocked = self.world._slice(height)
        planner = self.world.planner
        here = [self.world.to_harness(self.world.state_of(v)['position']) for v in self.names]
        lo, hi = self.p['radius_m']
        radii = radii or [r] + [x for x in (r - 0.2, r + 0.2, r - 0.35) if lo + 0.15 <= x <= hi - 0.15]
        for d in spread_deg:
            for rr in radii:
                a = angle + math.radians(d)
                n = (math.cos(a), math.sin(a))
                pair = [(centre[0] + rr * n[0], centre[1] + rr * n[1]), (centre[0] - rr * n[0], centre[1] - rr * n[1])]
                if math.dist(here[0][:2], pair[1]) + math.dist(here[1][:2], pair[0]) < \
                        math.dist(here[0][:2], pair[0]) + math.dist(here[1][:2], pair[1]):
                    pair = pair[::-1]
                ok = True
                for p, q in zip(here, pair):
                    i, j = planner.ij(q)
                    if not (0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1]) or blocked[i, j] \
                            or (math.dist(p[:2], q) > 0.3 and self.world._checked_plan(p, q, blocked) is None):
                        ok = False
                        break
                if ok:
                    return pair
        return None

    async def _fly_slots(self, centre, angle, height, wait_s: float) -> bool:
        r = sum(self.p['radius_m']) / 2
        slots = self._drone_slots(centre, angle, r, spread_deg=(0,))
        self.slots, self.axis = slots, (math.cos(angle), math.sin(angle))
        if slots is None:
            return False
        end = time.time() + wait_s
        while time.time() < end and not self.world.done:
            arrived = 0
            for v, slot in zip(self.names, slots):
                st = await self.robots[v].state()
                p = st['position']
                await self.robots[v].goal((slot[0], slot[1], height), math.atan2(centre[1] - p[1], centre[0] - p[0]))
                await self._aim(v, st, centre)
                arrived += math.dist(p[:2], slot) < 0.3
            await self._look()
            self._publish('facing', self.tracker.estimate())
            if arrived == len(self.names):
                return True
            await asyncio.sleep(0.1)
        return False

    async def _aim(self, v, st, centre) -> None:
        p = st['position']
        z = self.tracker.marker_z if self.tracker.marker_z is not None else self.tracker.default_marker_z
        pitch = math.atan2(p[2] - z, max(0.5, math.dist(p[:2], centre)))
        if abs(pitch - st['gimbal_pitch']) > math.radians(3):
            await self.robots[v].command('set_gimbal', pitch=pitch)

    async def _find_facing(self, height, t_end, deadline_s) -> None:
        """Axis through the sign on which both drones see it widest (the board's normal)."""
        centre = self.tracker.estimate()[0]
        best = (-1.0, 0.0)
        angles = range(0, 180, 30)
        wait_s = 25.0
        # On a continuous clock, a full survey of the board can consume the entire
        # short photo assignment. An unclipped OCR-verified face is already a usable view.
        reuse = self.required_text and not self.world.step_s and deadline_s < len(angles) * wait_s
        for degrees in angles:
            angle = math.radians(degrees)
            if self.world.now_sim() > t_end or self.world.done or (reuse and self.facing_samples):
                break
            if not await self._fly_slots(centre, angle, height, wait_s):
                continue
            widths = []
            for _ in range(3):                               # a few frames once settled
                await self._look()
                widths.append(min(self._sees(v) for v in self.names))
                await asyncio.sleep(0.2)
            score = float(np.median(widths))
            self.log({'what': 'facing_probe', 'axis_deg': degrees, 'width_px': round(score, 1)})
            if score > best[0]:
                best = (score, angle)
            centre = self.tracker.estimate()[0]              # refined by the new views
        fitted = self._fit_normal()
        if fitted is not None:
            self.axis_angle = fitted[0]
            self.log({'what': 'facing_found', 'axis_deg': round(math.degrees(fitted[0]) % 180),
                      'samples': len(self.facing_samples), 'fit_error': round(fitted[1], 3)})
        elif self.required_text and self.facing_samples and best[0] <= 0:
            self.axis_angle = max(self.facing_samples, key=lambda sample: sample[1])[0]
            self.log({'what': 'facing_found', 'source': 'readable_board_view',
                      'axis_deg': round(math.degrees(self.axis_angle) % 180), 'samples': len(self.facing_samples)})
        else:                                                # too few views: the widest probe
            self.axis_angle = best[1]
            self.log({'what': 'facing_found', 'axis_deg': round(math.degrees(best[1]) % 180), 'width_px': round(best[0], 1)})

    def _fit_normal(self):
        """Normal direction n (mod 180) minimising sum (y - K |cos(b - n)|)^2 over the width samples."""
        if len(self.facing_samples) < 20:
            return None
        b = np.array([s[0] for s in self.facing_samples])
        y = np.array([s[1] for s in self.facing_samples])
        spread = np.ptp(np.unwrap(np.sort(np.mod(2 * b, 2 * np.pi)))) / 2
        if spread < math.radians(60):                       # views from too narrow a range of directions
            return None
        best = None
        for n in np.radians(np.arange(0, 180, 1.0)):
            c = np.abs(np.cos(b - n))
            k = float(c @ y / max(1e-9, c @ c))
            err = float(np.mean((y - k * c) ** 2)) / max(1e-9, float(np.mean(y ** 2)))
            if best is None or err < best[1]:
                best = (float(n), err)
        return best

    def _rover_slot(self, centre, r):
        """Prefer a clear camera position reachable within the ground robot's steering range."""
        blocked = self.world.planner.grid(0.08, 0.75, radius=0.45)
        rover = next(iter(self.rovers))
        x, y, _, heading = self.world.rover_pose(rover)
        caps = self.world.rovers[rover]
        wheelbase = caps.get('wheelbase_m', 0.46)
        max_steer = math.radians(0.98 * caps.get('max_steering_deg', 30))
        options = []
        for side in (0.0, math.pi):
            for off in (35, -35, 20, -20, 50, -50):
                a = self.axis_angle + side + math.radians(off)
                q = (centre[0] + r * math.cos(a), centre[1] + r * math.sin(a))
                i, j = self.world.planner.ij(q)
                if 0 <= i < blocked.shape[0] and 0 <= j < blocked.shape[1] and not blocked[i, j] \
                        and not any(math.dist(q, f) < 0.4 for f in self._rover_failed):
                    dx, dy = q[0] - x, q[1] - y
                    distance = math.hypot(dx, dy)
                    lateral = -math.sin(heading) * dx + math.cos(heading) * dy
                    # Required curvature of a single arc from the current pose to the candidate.
                    turn = math.atan2(2 * wheelbase * abs(lateral), distance * distance)
                    options.append((distance > 0.3 and turn > max_steer, distance, q))
        if not options:
            return None
        return min(options)[2]

    def _reframe_inscription(self, centre, radius, now):
        """Try another board viewing direction after the cameras settle without a readable inscription."""
        if not self.required_text or not self.slots:
            self._air_unreadable_since = None
            return
        settled = all(math.dist(self.world.to_harness(self.world.state_of(v)['position'])[:2], slot) < 0.25
                      for v, slot in zip(self.names, self.slots))
        if not settled or all(self._sees(v) >= 30 for v in self.names):
            self._air_unreadable_since = None
            return
        if self._air_unreadable_since is None:
            self._air_unreadable_since = now
        if now - self._air_unreadable_since < 3 * self.p['hold_s']:
            return

        a, b = self.slots
        failed = math.atan2(a[1] - b[1], a[0] - b[0]) % math.pi
        self._failed_reading_axes.append(failed)
        candidates = [bearing for bearing, _ in sorted(self.facing_samples, key=lambda sample: -sample[1])]
        candidates.extend(failed + math.radians(d) for d in (30, -30, 60, -60, 90))
        checked = list(self._failed_reading_axes)
        self._air_unreadable_since = now
        for angle in candidates:
            if any(abs(math.remainder(angle - previous, math.pi)) < math.radians(20) for previous in checked):
                continue
            checked.append(angle)
            slots = self._drone_slots(centre, angle, radius, spread_deg=(0,))
            if slots is not None:
                self.axis_angle, self.slots, self._slots_at = angle, slots, time.time()
                self._air_unreadable_since = None
                self.log({'what': 'sign_photo_reframed', 'old_deg': round(math.degrees(failed), 1),
                          'new_deg': round(math.degrees(angle) % 180, 1)})
                return
        # Re-evaluate earlier directions after another dwell if the live map changes.
        self._failed_reading_axes = [failed]

    async def _formation_step(self, est, height) -> None:
        centre = est[0]
        r = sum(self.p['radius_m']) / 2
        if self.slots is None or time.time() - getattr(self, '_slots_at', 0) > 3.0:
            self.slots = self._drone_slots(centre, self.axis_angle, r)
            self._slots_at = time.time()
        now = self.world.now_sim()
        self._reframe_inscription(centre, r, now)
        slots = self.slots
        for v, slot in zip(self.names, slots or ()):
            st = await self.robots[v].state()
            p = st['position']
            await self.robots[v].goal((slot[0], slot[1], height), math.atan2(centre[1] - p[1], centre[0] - p[0]))
            await self._aim(v, st, centre)
        rover = next(iter(self.rovers))
        nav = self.world.rover_nav.get(rover)
        arrived = nav is not None and nav.state == 'arrived'
        # The ground camera can reach its goal while seeing only the sign's lower line.
        # Allow time for a full hold and fresh readings before trying another photo position.
        if self.required_text and arrived and not self._sees(rover):
            if self._unreadable_since is None:
                self._unreadable_since = now
        else:
            self._unreadable_since = None
        unreadable = self._unreadable_since is not None and now - self._unreadable_since >= 3 * self.p['hold_s']
        if self.rover_slot is None or (nav is not None and nav.state == 'failed') or unreadable:
            if self.rover_slot is not None:
                self._rover_failed.append(self.rover_slot)
                self.log({'what': 'rover_failed', 'goal': [round(c, 2) for c in self.rover_slot],
                          'error': 'inscription unreadable at rest' if unreadable else nav.error})
            self._unreadable_since = None
            self.rover_slot = self._rover_slot(centre, r)
            if self.rover_slot is None and self._rover_failed:
                self._rover_failed = []                      # all stands tried: the map has changed since, retry
            if self.rover_slot is not None:
                self.log({'what': 'rover_goal', 'goal': [round(c, 2) for c in self.rover_slot]})
        if self.rover_slot is not None:
            q = self.rover_slot
            await self.rovers[rover].goal((q[0], q[1], 0.0), math.atan2(centre[1] - q[1], centre[0] - q[0]))
        self._maybe_hold_all(centre)

    def _maybe_hold_all(self, centre) -> None:
        lo, hi = self.p['radius_m']
        hlo, hhi = self.p['height_m']
        ps = [self.world.to_harness(self.world.state_of(v)['position']) for v in self.names]
        rover = next(iter(self.rovers))
        rx, ry, _, _ = self.world.rover_pose(rover)
        radii = [math.dist(p[:2], centre) for p in ps] + [math.dist((rx, ry), centre)]
        a = [math.atan2(p[1] - centre[1], p[0] - centre[0]) for p in ps]
        angle = abs(math.degrees(math.remainder(a[0] - a[1], math.tau)))
        seen = {v: self._sees(v) >= 30 for v in self.observers}
        checks = {'radius': all(lo + 0.2 <= x <= hi - 0.2 for x in radii), 'angle': angle >= self.p['min_angle_deg'] + 10,
                  'height': all(hlo + 0.1 <= p[2] <= hhi - 0.1 for p in ps), 'marker': all(seen.values())}
        self.check = {**checks, 'radii': [round(x, 2) for x in radii], 'angle_deg': round(angle, 1),
                      'heights': [round(p[2], 2) for p in ps], 'seen': seen}
        if all(checks.values()) and self.world.now_sim() - self.hold_until > 2.0:   # simulation seconds
            self.world.blind_until = self.world.now_sim() + self.p['hold_s'] + 1.5
            self.hold_until = self.world.blind_until
            self.log({'what': 'formation_hold', 'radii': self.check['radii'], 'angle': round(angle),
                      'heights': self.check['heights']})

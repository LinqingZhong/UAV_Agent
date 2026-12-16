"""An odometry-aligned Go2 task map. Only consumes the current task's telemetry."""

import math


class TaskMap:
    def __init__(self):
        self.origin = None
        self.epoch = None
        self.pose = None
        self.invalid = False
        self.cells = {}
        self.jobs = {}
        self.resolution = 0.15

    def xy(self, point):
        x, y, yaw = self.origin
        a, b = point[0] - x, point[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        return [round(a * c + b * s, 3), round(b * c - a * s, 3)]

    def consume(self, kind, **data):
        if kind == 'home':
            self.__init__()
            self.origin = (*data['position'][:2], data['heading'])
        if self.origin is None or self.invalid:
            return
        if kind == 'map':
            m = data['frame']
            if m.get('status') != 'ready' or m.get('frame_id') != 'odom' or not m.get('epoch'):
                return
            if self.epoch and self.epoch != m['epoch']:
                self.invalid = True
                self.cells.clear()
                self.jobs.clear()
                return
            self.epoch = m['epoch']
            self.resolution = m['voxel_m']
            # Suppress the ground band on the flat test floor. Keep vertical surfaces.
            z = m['position'][2]
            for x, y, h in m['occupied']:
                if max(self.resolution / 2 + 0.025, z - 0.18) <= h <= z + 1.1:
                    self.cells[(x, y)] = None
            return
        job = data.get('job') if kind in ('accepted', 'receipt') else None
        if kind in ('state', 'sample'):
            job = data['state'].get('active_job')
            odom = data['state'].get('odometry') or {}
            if odom.get('position'):
                self.pose = self.xy(odom['position'])
        if not job or not job.get('id'):
            return
        params = job.get('params') or {}
        if params.get('frame') != 'map' or not params.get('points'):
            return
        j = self.jobs.setdefault(job['id'], dict(id=job['id'], point=self.xy(params['points'][0])))
        j['status'] = job.get('status')
        if params.get('observe_yaw_rad') is not None:
            j['turn'] = round(math.remainder(params['observe_yaw_rad'] - self.origin[2], math.tau), 4)
            return
        plan = job.get('planner_map') or {}
        if plan.get('frame') != 'odom':
            return
        if plan.get('target'):
            j['target'] = self.xy(plan['target'])
        for key in ('global', 'local'):
            route = plan.get(key) or []
            if len(route) >= 2:
                local = [self.xy(p) for p in route]
                if key == 'global':
                    j.setdefault('initial', local)
                j[key] = local

    def snapshot(self, exploration=None):
        result = dict(
            frame='mission',
            pose=self.pose,
            resolution=self.resolution,
            invalid=self.invalid,
            cells=[self.xy(p) for p in self.cells],
            jobs=list(self.jobs.values()),
        )
        if exploration is not None and not self.invalid:
            result['coverage'] = exploration.snapshot()
        return result

    @classmethod
    def replay(cls, records):
        result = cls()
        for record in records:
            result.consume(**record)
        return result.snapshot()

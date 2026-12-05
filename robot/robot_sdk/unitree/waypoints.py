"""Validate routes and bridge SDK jobs to ROS 2 Foxy's FollowWaypoints action."""
from collections import deque
import math
import threading
import time
import uuid



def route_params(params):
    if set(params) - {'frame', 'points', 'task_id', 'execution'}:
        raise ValueError('unknown waypoint parameter')
    frame = params.get('frame')
    if frame not in ('base_link', 'map'):
        raise ValueError('frame must be base_link or map')
    points = params.get('points')
    if not isinstance(points, list) or not points:
        raise ValueError('points must be a nonempty list')
    normalized = []
    for p in points:
        if not isinstance(p, (tuple, list)) or len(p) not in (2, 3):
            raise ValueError('each point must contain x, y and optionally z')
        if len(p) == 2 and frame == 'map':
            raise ValueError('map points need the target body height z')
        if not all(type(v) in (int, float) and math.isfinite(v) for v in p):
            raise ValueError('all coordinates must be finite numbers')
        normalized.append([float(v) for v in p] + ([0.] if len(p) == 2 else []))
    task_id = params.get('task_id')
    if 'task_id' in params and (not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 128):
        raise ValueError('task_id must be a nonempty string of at most 128 characters')
    execution = params.get('execution', 'preview')
    if execution not in ('preview','live'):
        raise ValueError('execution must be preview or live')
    return {'frame': frame, 'points': normalized, 'task_id': task_id, 'execution': execution}


class RouteJob:
    def __init__(self, params):
        self.id = uuid.uuid4().hex[:12]
        self.op, self.params = 'follow_waypoints', dict(params)
        self.status, self.t0, self.t1 = 'running', time.time(), None
        self.result = self.error = None
        self.phase = 'submitting'
        self.goal_id = None
        self.current_waypoint = None
        self.cancel = threading.Event()
        self.drive_stop_reason = None
        self.drive_epoch = None
        self.odom_motion = False
        self.plan = None
        self.plan_stamp = 0.

    def to_dict(self):
        plan = None
        if self.plan:
            plan = dict(frame=self.plan['frame'], target=self.plan['target'])
            for kind in ('global', 'local'):
                sample = self.plan.get(kind)
                if sample and time.monotonic() - sample[0] < 2.:
                    plan[kind] = sample[1]
        return dict(id=self.id, op=self.op, params=self.params, status=self.status, result=self.result, error=self.error,
                    t0=self.t0, t1=self.t1, elapsed_s=(self.t1 or time.time()) - self.t0, planner_map=plan, phase=self.phase, goal_id=self.goal_id, drive_stop_reason=self.drive_stop_reason, odom_motion=self.odom_motion,
                    current_waypoint=self.current_waypoint, total_waypoints=len(self.params['points']))


class Routes:
    def __init__(self, backend):
        self.backend = backend
        self.jobs = {}
        self.tasks = {}
        self.active = None
        self.drive = None
        self.changed = threading.Condition()

    def submit(self, params):
        params = route_params(params)
        with self.changed:
            task_id = params['task_id']
            if task_id in self.tasks:
                job = self.tasks[task_id]
                if job.params != params:
                    raise RuntimeError('task_id already used for a different route')
                return job
            if self.active:
                raise RuntimeError('another route is active')
            if self.drive and self.drive.manual_until:
                raise RuntimeError('请先松开速度控制键，再提交航点')
            if not self.backend.ready():
                raise ConnectionError('waypoint action server unavailable')
            if params['execution'] == 'live':
                if self.drive is None:
                    raise ConnectionError('机载底盘执行未配置')
                reason = self.drive.reason()
                if reason:
                    raise ConnectionError(reason)
            job = RouteJob(params)
            if params['execution'] == 'live':
                job.drive_epoch = self.drive.lease_epoch
            self.jobs[job.id] = self.active = job
            if task_id:
                self.tasks[task_id] = job
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
            return job

    def _run(self, job):
        def update(**values):
            with self.changed:
                for key, value in values.items():
                    setattr(job, key, value)
        try:
            status, missed = self.backend.follow(job.params, job.cancel, update)
            phase = {4: 'succeeded', 5: 'canceled', 6: 'aborted'}.get(status, 'unknown')
            result = {'ros_status': status, 'missed_waypoints': missed}
            ok = phase == 'succeeded' and not missed
            error = None if ok else {'message': 'waypoint result: ' + phase}
        except Exception as exc:
            phase, result, ok, error = 'failed', None, False, {'message': str(exc)}
        with self.changed:
            job.status, job.phase = ('done' if ok else 'error'), phase
            job.result, job.error, job.t1 = result, error, time.time()
            if self.drive and job.params['execution'] == 'live':
                self.drive.stop()
            self.active = None
            self.changed.notify_all()

    def snapshot(self, job_id, wait=0.0):
        with self.changed:
            job = self.jobs[job_id]
            self.changed.wait_for(lambda: job.status != 'running', timeout=wait)
            return job.to_dict()

    def cancel(self, job_id):
        with self.changed:
            job = self.jobs[job_id]
            if job.status == 'running':
                job.cancel.set()
                if self.drive and job.params['execution'] == 'live':
                    self.drive.stop()
            return dict(job.to_dict(), cancel_requested=job.cancel.is_set())


def future_event(future):
    ready = threading.Event()
    future.add_done_callback(lambda _: ready.set())
    return ready


class WaypointAction:
    def __init__(self, node, namespace, odom_topic):
        from nav2_msgs.action import FollowWaypoints
        from nav_msgs.msg import Odometry
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        self.node = node
        self.name = namespace.rstrip('/') + '/follow_waypoints'
        self.client = ActionClient(node, FollowWaypoints, self.name)
        self.odom = None
        self.pose_history = deque(maxlen=150)
        self.odom_sub = node.create_subscription(Odometry, odom_topic, self._odom, qos_profile_sensor_data)

    def _odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
        if self.odom and self.odom[1]['stamp_s'] == stamp:
            return
        self.odom = (time.monotonic(), {'frame': msg.header.frame_id, 'child_frame': msg.child_frame_id,
                     'stamp_s': stamp,
                     'position': [p.x, p.y, p.z], 'orientation_xyzw': [q.x, q.y, q.z, q.w]})

        if self.pose_history and stamp < self.pose_history[-1]['stamp_s']:
            self.pose_history.clear()
        self.pose_history.append(self.odom[1])

    def pose_for_path(self, stamp):
        if not self.pose_history or time.monotonic() - self.odom[0] > .5:
            return None
        p = min(self.pose_history, key=lambda p: abs(p['stamp_s'] - stamp))
        if p['frame'].lstrip('/') == 'odom' and abs(p['stamp_s'] - stamp) < .1:
            return p

    def odometry(self):
        sample = self.odom
        return dict(sample[1], received_age_s=round(time.monotonic() - sample[0], 3)) if sample else None

    def ready(self):
        return self.client.server_is_ready()

    def follow(self, params, cancel, update):
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import FollowWaypoints
        from unique_identifier_msgs.msg import UUID
        goal = FollowWaypoints.Goal()
        for x, y, z in params['points']:
            p = PoseStamped()
            p.header.frame_id = params['frame']
            p.header.stamp = self.node.get_clock().now().to_msg()
            p.pose.position.x, p.pose.position.y, p.pose.position.z = x, y, z
            p.pose.orientation.w = 1.
            goal.poses.append(p)
        uid = uuid.uuid4()
        update(goal_id=uid.hex)
        sent = self.client.send_goal_async(goal, goal_uuid=UUID(uuid=list(uid.bytes)),
            feedback_callback=lambda msg: update(current_waypoint=int(msg.feedback.current_waypoint)))
        # Keep the job active if the reply is late. Releasing it could submit a second route.
        future_event(sent).wait()
        handle = sent.result()
        if not handle.accepted:
            raise RuntimeError('waypoint action rejected the route')
        update(phase='tracking')
        result = handle.get_result_async()
        done = future_event(result)
        while not done.wait(0.1):
            if cancel.is_set():
                update(phase='cancel_requested')
                reply = handle.cancel_goal_async()
                def cancel_reply(future):
                    try:
                        accepted = bool(future.result().goals_canceling)
                    except Exception:
                        accepted = False
                    if not accepted and not done.is_set():
                        update(phase='cancel_unconfirmed')
                reply.add_done_callback(cancel_reply)
                done.wait()
                break
        response = result.result()
        return response.status, list(response.result.missed_waypoints)

"""HTTP transport for the Unitree SDK, hosted alongside the ROS 2 waypoint executor."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

from .waypoints import Routes, WaypointAction


def serve(routes, robot_id, host, port, token, monitor=None, lidar=None, fusion=None):
    routes.fusion = fusion
    routes.lidar = lidar

    class WaypointHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, obj, status=200):
            data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _fail(self, exc, status):
            self._json({'ok': False, 'error': str(exc), 'type': type(exc).__name__}, status)

        def do_GET(self):
            self._dispatch('GET')

        def do_POST(self):
            self._dispatch('POST')

        def _dispatch(self, method):
            if not token or self.headers.get('Authorization') != 'Bearer ' + token:
                return self._json({'ok': False, 'error': 'unauthorized'}, 401)
            url = urlsplit(self.path)
            path = url.path.rstrip('/')
            try:
                if method == 'GET' and path in ('/health', '/state'):
                    ready = routes.backend.ready()
                    data = {
                        'kind': 'unitree',
                        'robot_id': robot_id,
                        'action': routes.backend.name,
                        'action_available': ready,
                        'capabilities': ['follow_waypoints', 'cancel_job'],
                    }
                    if fusion is not None:
                        data['capabilities'].append('fusion_frame')
                    if monitor is not None:
                        data['capabilities'] += ['telemetry', 'front_camera']
                    if lidar is not None:
                        data['capabilities'].append('map3d')
                    if routes.drive is not None:
                        data['capabilities'].append('velocity')
                        via = getattr(routes.backend, 'via_client', None)
                        if via is not None and via.server_is_ready():
                            data['capabilities'].append('return_via')
                        if lidar and callable(getattr(routes.drive, 'turn', None)):
                            data['capabilities'].append('observation_turn')
                            data['capabilities'].append('search_sweep')
                        data['chassis'] = routes.drive.state()
                    if path == '/health':
                        return self._json(dict(data, ok=ready))
                    with routes.changed:
                        active = routes.active.to_dict() if routes.active else None
                    return self._json(
                        {
                            'ok': True,
                            'state': dict(
                                data,
                                odometry=routes.backend.odometry(),
                                active_job=active,
                                monitor=monitor.state() if monitor else None,
                            ),
                        }
                    )
                if method == 'GET' and path == '/projection-preview' and monitor and lidar:
                    from .projection_preview import preview

                    return self._json(preview(monitor, lidar))
                if method == 'GET' and path == '/fusion':
                    if fusion is None:
                        raise ConnectionError('stamped fusion feed is not configured')
                    return self._json(fusion.read())
                if method == 'GET' and path == '/map3d' and lidar is not None:
                    return self._json(lidar.read())
                if method == 'GET' and path == '/camera' and monitor is not None:
                    if parse_qs(url.query).get('preview') == ['1']:
                        stamp, jpeg = monitor.capture(max_age=0.14)
                    else:
                        stamp, jpeg = monitor.capture()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(jpeg)))
                    self.send_header(
                        'X-Image-Meta', json.dumps({'source': 'go2_front', 'received_unix_s': stamp})
                    )
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                wait = float(parse_qs(url.query).get('wait', ['0'])[0])
                if not math.isfinite(wait) or wait < 0 or wait > threading.TIMEOUT_MAX:
                    raise ValueError('invalid wait duration')
                if method == 'POST':
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 <= size <= 262144:
                        return self._json({'ok': False, 'error': 'invalid body size'}, 413)
                    body = json.loads(self.rfile.read(size) or b'{}')
                    if not isinstance(body, dict):
                        raise ValueError('expected a JSON object')
                if method == 'POST' and path in ('/velocity', '/goal/stop') and routes.drive is not None:
                    routes.drive.manual(body, release=path == '/goal/stop')
                    return self._json({'ok': True})
                if method == 'POST' and path == '/command':
                    if body.get('op') != 'follow_waypoints' or not isinstance(body.get('params'), dict):
                        raise ValueError('expected follow_waypoints with params')
                    job = routes.submit(body['params'])
                    data = routes.snapshot(job.id, wait)
                    if not wait:
                        return self._json(data, 202)
                    return self._json(data, {'running': 408, 'done': 200, 'error': 409}[data['status']])
                parts = path.split('/')
                if parts[1:2] == ['jobs'] and len(parts) >= 3:
                    job_id = unquote(parts[2])
                    if method == 'GET' and len(parts) == 3:
                        return self._json(routes.snapshot(job_id, wait))
                    if method == 'POST' and parts[3:] == ['cancel']:
                        return self._json(routes.cancel(job_id))
                    if method == 'POST' and parts[3:] == ['finish-sweep']:
                        return self._json(routes.finish_sweep(job_id, body.get('task_id')))
                return self._json({'ok': False, 'error': 'unknown SDK endpoint'}, 404)
            except KeyError:
                self._json({'ok': False, 'error': 'unknown job'}, 404)
            except (ValueError, TypeError, OverflowError) as exc:
                self._fail(exc, 400)
            except ConnectionError as exc:
                self._fail(exc, 503)
            except RuntimeError as exc:
                self._fail(exc, 409)

    return ThreadingHTTPServer((host, port), WaypointHandler)


def run(cfg, host, port, token):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    if not token:
        raise ValueError('set a bearer token for the Unitree gateway')
    rclpy.init(args=[])
    node = rclpy.create_node('unitree_sdk_gateway')
    backend = WaypointAction(node, cfg['namespace'], cfg['odom_topic'])
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    from .monitor import Monitor

    monitor = Monitor(node, cfg['monitor']) if cfg.get('monitor') else None
    routes = Routes(backend)
    if cfg.get('chassis'):
        from .chassis import WaypointDrive

        routes.drive = WaypointDrive(node, routes, cfg['namespace'], cfg['chassis'])
    lidar = None
    if cfg.get('mapping'):
        from .map_feed import LidarMap

        lidar = LidarMap(node, backend, cfg['mapping'])
        from .planner_map import PlannerMap

        PlannerMap(node, routes, cfg['namespace'])
    fusion = None
    if cfg.get('fusion', {}).get('enabled'):
        if lidar is None:
            raise ValueError('fusion requires registered odom cloud')
        from .fusion_feed import FusionFeed

        fusion = FusionFeed(node, backend, lidar, cfg['fusion'])
    server = serve(routes, cfg['robot_id'], host, port, token, monitor, lidar, fusion)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        executor.shutdown()
        thread.join()
        backend.client.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

from __future__ import annotations

import argparse
import asyncio
import json
import math
import threading
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .instruction_agent import InstructionAgent
from .memory import MissionMemory
from .mission import Assignment, InstructionMission, PlanInbox
from .models import InternVL
from .simulation import SCENES, FixtureModel, Go2RoomRobot, RoomRobot, simulation_skills

PAGE = Path(__file__).with_name('simulation_viewer.html')
ACTIVE_EVENTS = {
    'instruction_planned',
    'takeoff_started',
    'takeoff_completed',
    'view_selected',
    'waypoint_submitted',
    'waypoint_arrived',
    'observation',
    'view_checked',
    'target_found',
    'instruction_step',
    'skill_failed',
    'mission_finished',
    'mission_blocked',
}


class Viewer:
    """A loopback-only snapshot of a running simulated mission."""

    def __init__(self, port: int, start_event: asyncio.Event):
        self.start_event = start_event
        self.loop = asyncio.get_running_loop()
        self.lock = threading.Lock()
        self.snapshot: dict = {'phase': 'loading'}
        self.traces: list[dict] = []
        self.camera = b''
        page = PAGE.read_bytes()
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, code: int, kind: str, body: bytes = b'') -> None:
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def do_GET(self) -> None:
                url = urlsplit(self.path)
                path = url.path
                if path == '/':
                    self.send(200, 'text/html; charset=utf-8', page)
                elif path == '/api/state':
                    with viewer.lock:
                        state = viewer.snapshot
                    self.send(200, 'application/json', json.dumps(state, ensure_ascii=False).encode())
                elif path == '/camera.jpg':
                    with viewer.lock:
                        camera = viewer.camera
                    self.send(200 if camera else 404, 'image/jpeg', camera)
                elif path == '/api/trace':
                    with viewer.lock:
                        traces = viewer.traces
                    try:
                        index = int(parse_qs(url.query).get('decision', [len(traces)])[0])
                    except ValueError:
                        self.send(400, 'text/plain')
                        return
                    if 1 <= index <= len(traces):
                        payload = {'decision': index, 'count': len(traces), **traces[index - 1]}
                        self.send(200, 'application/json', json.dumps(payload).encode())
                    else:
                        self.send(404, 'text/plain')
                elif path == '/favicon.ico':
                    self.send(204, 'text/plain')
                else:
                    self.send(404, 'text/plain')

            def do_POST(self) -> None:
                if self.path != '/api/start':
                    self.send(404, 'text/plain')
                    return
                if self.headers.get('Origin') not in (None, f'http://127.0.0.1:{viewer.server.server_port}'):
                    self.send(403, 'text/plain')
                    return
                with viewer.lock:
                    available = viewer.snapshot.get('phase') in ('ready', 'finished')
                    if available:
                        viewer.snapshot = {**viewer.snapshot, 'phase': 'starting'}
                if available:
                    viewer.loop.call_soon_threadsafe(viewer.start_event.set)
                self.send(204 if available else 409, 'text/plain')

        self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def publish(self, snapshot: dict, camera: bytes, traces: list[dict]) -> None:
        with self.lock:
            self.snapshot, self.camera, self.traces = snapshot, camera, traces

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


async def publish_run(
    viewer: Viewer,
    room: RoomRobot,
    agent: InstructionAgent | None,
    context: dict,
    phase: str,
    result: dict | None = None,
) -> None:
    observations = agent.memory.context(agent.device, 48)['recent'] if agent else []
    events = [event for event in observations if event['event'] in ACTIVE_EVENTS][-20:]
    last_waypoint = next(
        (event['data'] for event in reversed(events) if event['event'] == 'waypoint_submitted'), None
    )
    if last_waypoint and agent and not agent.active:
        last_waypoint = None
    traces = [dict(trace) for trace in (agent.view_traces or [])] if agent else []
    snapshot = {
        **context,
        'phase': phase,
        'robot': await room.state(),
        'path': list(room.history),
        'events': events,
        'current_goal': last_waypoint,
        'agent_status': agent.status if agent else 'pending',
        'actions': agent.actions if agent else 0,
        'found': bool(agent and agent.evidence),
        'covered': len(agent.covered) if agent else 0,
        'metrics': room.metrics() if result else None,
        'result': result,
        'memory': str(agent.memory.directory) if agent else None,
        'trace_count': len(traces),
        'trace_selected': traces[-1].get('selected') if traces else None,
    }
    viewer.publish(snapshot, room.render_view(), traces)


async def run_viewer(args: argparse.Namespace) -> None:
    scene = SCENES[args.scene]
    ground = getattr(args, 'robot', 'owl') == 'go2'
    room_type = Go2RoomRobot if ground else RoomRobot
    if ground and args.edge_model:
        raise ValueError('Go2 uses explicit ground instructions')
    spec = {
        'instruction': args.instruction,
        'exploration': {'max_actions': args.max_actions, 'strategy': args.exploration_strategy},
    }
    if not args.map_limited:
        spec['bounds'] = {'min_m': scene.lower, 'max_m': scene.upper}
    mission = InstructionMission.parse(spec)
    context = {
        'scene': args.scene,
        'bounds': [scene.lower, scene.upper],
        'instruction': args.instruction,
        'obstacles': [asdict(obstacle) for obstacle in scene.obstacles],
        'target': scene.target,
        'max_actions': args.max_actions,
        'map_radius_m': (
            min(scene.map_radius_m, 2.5)
            if mission.map_limited
            else scene.map_radius_m
            if math.isfinite(scene.map_radius_m)
            else None
        ),
    }
    model = InternVL(args.edge_model, args.device) if args.edge_model else FixtureModel()
    start_event = asyncio.Event()
    viewer = Viewer(args.port, start_event)
    try:
        print(f'http://127.0.0.1:{viewer.server.server_port}/', flush=True)
        await publish_run(viewer, room_type(mission, scene=scene), None, context, 'ready')
        while True:
            await start_event.wait()
            start_event.clear()
            stamp = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
            memory = MissionMemory(args.output / stamp)
            room = room_type(mission, scene=scene, step_s=args.step_s)
            agent = (
                room.agent(memory)
                if ground
                else InstructionAgent(
                    simulation_skills(room, 'SIM-01', memory.directory),
                    model,
                    PlanInbox(Assignment(1, 'execute')),
                    memory,
                    trace_views=True,
                )
            )
            task = asyncio.create_task(agent.run())
            try:
                while not task.done():
                    await publish_run(viewer, room, agent, context, 'running')
                    await asyncio.wait((task,), timeout=0.16)
                result = task.result()
                memory.record(
                    agent.device,
                    agent.inbox.current.revision,
                    'sim_path',
                    positions=room.history,
                    routes=room.routes,
                    metrics=room.metrics(),
                )
                (memory.directory / 'waypoint_traces.json').write_text(
                    json.dumps(agent.view_traces), encoding='utf-8'
                )
                await publish_run(viewer, room, agent, context, 'finished', result)
                print(
                    json.dumps(
                        {
                            'status': result['status'],
                            'cleanup': result['cleanup'],
                            'memory': str(memory.directory),
                            'metrics': room.metrics(),
                        }
                    ),
                    flush=True,
                )
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                memory.close()
    finally:
        viewer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='View an autonomous indoor simulation in the local browser')
    parser.add_argument('--edge-model', help='local model path; optional for map_area simulation')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=8784)
    parser.add_argument('--scene', choices=SCENES, default='dense')
    parser.add_argument('--robot', choices=('owl', 'go2'), default='owl')
    parser.add_argument(
        '--map-limited', action='store_true', help='omit mission bounds and use observed free space'
    )
    parser.add_argument('--max-actions', type=int, default=36)
    parser.add_argument('--exploration-strategy', choices=('heuristic', 'frontier'), default='heuristic')
    parser.add_argument('--step-s', type=float, default=0.075)
    parser.add_argument('--instruction')
    parser.add_argument('--output', type=Path, default=Path('outputs/harness'))
    try:
        options = parser.parse_args()
        if not options.instruction:
            options.instruction = (
                '导航到(2,0)，拍照，返回起点'
                if options.robot == 'go2'
                else 'Find a blue water bottle, then return to the starting point and land.'
            )
        asyncio.run(run_viewer(options))
    except KeyboardInterrupt:
        pass

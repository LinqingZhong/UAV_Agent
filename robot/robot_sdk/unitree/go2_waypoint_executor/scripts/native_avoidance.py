"""ROS transport for the Go2 ObstaclesAvoidClient velocity protocol (1.0.0.2)."""

import json
import time

from unitree_api.msg import Request, Response

SWITCH_SET = 1001
SWITCH_GET = 1002
AVOID_MOVE = 1003
SELECT_SOURCE = 1004
RPC_TIMEOUT_S = 1.0
POLL_INTERVAL_S = 0.5


class RequestRejected(RuntimeError):
    """The service returned an explicit error for this request."""


class NativeAvoidance:
    def __init__(self, node, live):
        self.node = node
        self.live = live
        topic = 'api/obstacles_avoid/request' if live else 'obstacles_avoid/request_preview'
        self.publisher = node.create_publisher(Request, topic, 10)
        if live:
            self.responses = node.create_subscription(
                Response, 'api/obstacles_avoid/response', self.on_reply, 10
            )
        self.pending = None
        self.reply = None
        self.claim_attempted = False
        self.next_poll = 0.0
        node.get_logger().info(f'Native avoidance output: {self.publisher.topic_name}')

    def on_reply(self, msg):
        identity = msg.header.identity
        if (identity.id, identity.api_id) == self.pending:
            self.reply = msg

    def send(self, api, parameters):
        msg = Request()
        msg.header.identity.id = time.time_ns()
        msg.header.identity.api_id = api
        msg.header.policy.noreply = api == AVOID_MOVE
        msg.parameter = json.dumps(parameters, allow_nan=False)
        if not msg.header.policy.noreply:
            self.pending = (msg.header.identity.id, api)
            self.reply = None
            self.deadline = time.monotonic() + RPC_TIMEOUT_S
        self.publisher.publish(msg)

    def move(self, vx, vy, yaw):
        self.send(AVOID_MOVE, {'x': vx, 'y': vy, 'yaw': yaw, 'mode': 0})

    def result(self):
        api = self.pending[1]
        self.pending = None
        if self.reply is None:
            raise RuntimeError(f'obstacles_avoid API {api} timed out')
        if self.reply.header.status.code:
            raise RequestRejected(f'obstacles_avoid API {api} returned {self.reply.header.status.code}')
        if api == SWITCH_GET:
            try:
                enabled = json.loads(self.reply.data)['enable']
                if type(enabled) is bool:
                    return enabled
            except (ValueError, TypeError, KeyError):
                pass
            raise RuntimeError('Invalid obstacles_avoid SwitchGet reply')

    def call(self, api, parameters, spin):
        self.send(api, parameters)
        while self.reply is None and time.monotonic() < self.deadline:
            spin()
        return self.result()

    def open(self, spin):
        if not self.live:
            return
        deadline = time.monotonic() + 8.0
        while not self.publisher.get_subscription_count() or not self.node.count_publishers(
            self.responses.topic_name
        ):
            if time.monotonic() >= deadline:
                raise RuntimeError('Native avoidance service not discovered')
            spin()
        if not self.call(SWITCH_GET, {}, spin):
            self.call(SWITCH_SET, {'enable': True}, spin)
            deadline = time.monotonic() + 2.0
            while not self.call(SWITCH_GET, {}, spin):
                if time.monotonic() >= deadline:
                    raise RuntimeError('Native avoidance is still disabled after SwitchSet')
                retry = time.monotonic() + 0.1
                while time.monotonic() < retry:
                    spin()
        # A lost acknowledgement can mean the service changed the source anyway.
        self.claim_attempted = True
        try:
            self.call(SELECT_SOURCE, {'is_remote_commands_from_api': True}, spin)
        except RequestRejected:
            self.claim_attempted = False
            raise
        settle_until = time.monotonic() + 0.5  # Settling interval in the vendor example.
        while time.monotonic() < settle_until:
            spin()
        if not self.call(SWITCH_GET, {}, spin):
            raise RuntimeError('Native avoidance disabled during source selection')
        self.next_poll = time.monotonic() + POLL_INTERVAL_S

    def monitor(self):
        """Poll without blocking the keyboard watchdog or zero commands."""
        if not self.live:
            return
        now = time.monotonic()
        if self.pending:
            if self.reply is not None or now >= self.deadline:
                if not self.result():
                    raise RuntimeError('Native avoidance disabled during the session')
                self.next_poll = now + POLL_INTERVAL_S
        elif now >= self.next_poll:
            self.send(SWITCH_GET, {})

    def close(self, spin):
        if not self.claim_attempted:
            return
        self.move(0.0, 0.0, 0.0)
        for attempt in range(2):
            try:
                self.call(SELECT_SOURCE, {'is_remote_commands_from_api': False}, spin)
                self.claim_attempted = False
                self.node.get_logger().info('Native avoidance returned the input to the remote')
                return
            except RuntimeError:
                if attempt:
                    raise
                self.node.get_logger().warn('Remote handover unconfirmed, retrying')

"""Sport lease acquisition and renewal for a direct ROS 2 velocity bridge."""

import json
import math
import os
import socket
import time
import uuid

from std_msgs.msg import String
from unitree_api.msg import Request, Response


class SportLease:
    APPLY = 101
    RENEW = 102

    def __init__(self, node, before_expiry):
        self.before_expiry = before_expiry
        self.request = node.create_publisher(Request, '/api/sport_lease/request', 1)
        node.create_subscription(Response, '/api/sport_lease/response', self.reply, 10)
        self.status = node.create_publisher(String, 'sport_lease_status', 1)
        self.name = f'{socket.gethostname()}/sport/{os.getpid()}'
        self.lease_id = 0
        self.term = 0.0
        self.expires = self.next_call = self.next_status = 0.0
        self.pending = None
        self.confirmed = False
        self.epoch = ''
        self.renewals = 0
        self.reason = '等待申请 Sport 租约'

    def valid(self):
        return self.confirmed and time.monotonic() < self.expires

    def publish(self):
        now = time.monotonic()
        msg = String()
        msg.data = json.dumps(
            dict(
                held=self.valid(),
                epoch=self.epoch,
                reason=self.reason,
                renewals=self.renewals,
                stamp=now,
                expires=self.expires,
            )
        )
        self.status.publish(msg)
        self.next_status = now + 0.1

    def invalidate(self, reason):
        # Attempt a final stop only while the last confirmed term still covers it.
        self.before_expiry()
        self.lease_id = 0
        self.confirmed = False
        self.epoch = ''
        self.expires = 0.0
        self.pending = None
        self.next_call = time.monotonic() + 0.5
        self.reason = reason
        self.publish()

    def reply(self, msg):
        ident = msg.header.identity
        if self.pending is None or (ident.id, ident.api_id) != self.pending[:2]:
            return
        _, op, sent, deadline = self.pending
        self.pending = None
        now = time.monotonic()
        if now >= deadline:
            self.invalidate('Sport 租约回执过期')
            return
        code = msg.header.status.code
        if code:
            detail = 'Sport 租约被占用或拒绝' if code in (3205, 3207) else 'Sport 租约请求失败'
            self.invalidate(f'{detail} ({code})')
            return
        if op == self.APPLY:
            try:
                grant = json.loads(msg.data)
                lease_id, micros = grant['id'], grant['term']
                if (
                    type(lease_id) is not int
                    or (lease_id == 0 or not -(2**63) <= lease_id < 2**63)
                    or type(micros) not in (int, float)
                ):
                    raise ValueError
                self.term = micros / 1e6
                if not math.isfinite(self.term) or self.term <= 0 or sent + self.term <= now:
                    raise ValueError
            except (ValueError, TypeError, KeyError, OverflowError):
                self.invalidate('Sport 租约授权返回无效')
                return
            self.lease_id = lease_id
            self.epoch = uuid.uuid4().hex
            self.renewals = 0
            self.reason = '已获租，等待首次续租确认'
            self.next_call = now
        else:
            self.renewals += 1
            self.confirmed = True
            self.reason = ''
            self.next_call = sent + 0.3 * self.term
        self.expires = sent + self.term
        self.publish()

    def tick(self):
        now = time.monotonic()
        if self.pending and now >= self.pending[3]:
            self.invalidate('Sport 租约服务未及时确认')
        elif self.lease_id and now >= self.expires:
            self.invalidate('Sport 租约已过期')
        if self.pending is None and now >= self.next_call:
            op = self.RENEW if self.lease_id else self.APPLY
            req = Request()
            req.header.identity.id = time.monotonic_ns()
            req.header.identity.api_id = op
            req.header.lease.id = self.lease_id
            req.parameter = json.dumps({'name': self.name} if op == self.APPLY else {})
            limit = min(now + 0.5 * self.term, self.expires) if self.lease_id else now + 1.0
            self.pending = (req.header.identity.id, op, now, limit)
            self.request.publish(req)
        if now >= self.next_status:
            self.publish()

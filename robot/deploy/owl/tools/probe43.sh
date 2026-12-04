#!/bin/bash
source /opt/ros/noetic/setup.bash; source /home/visbot/ros_ws/devel/setup.bash; export ROS_MASTER_URI=http://localhost:11311
/usr/bin/python3 - <<'EOF' 2>&1 | grep -v '^\['
import socket, struct, time, threading, collections, rospy
from mavros_msgs.srv import CommandLong
def crc_x25(data):
    crc = 0xFFFF
    for b in data:
        tmp = b ^ (crc & 0xFF); tmp = (tmp ^ (tmp << 4)) & 0xFF
        crc = ((crc >> 8) ^ (tmp << 8) ^ (tmp << 3) ^ (tmp >> 4)) & 0xFFFF
    return crc
def hb():
    payload = struct.pack('<IBBBBB', 0, 6, 8, 0, 3, 1)
    hdr = bytes([0xFE, len(payload), 0, 0, 0, 255, 190])
    return hdr + payload + struct.pack('<H', crc_x25(hdr[1:] + payload + bytes([50])))
rospy.init_node('gcs_sniff2', disable_signals=True)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.bind(('127.0.0.1', 14557)); sock.settimeout(0.3)
got = {}; stop = threading.Event()
def sniff():
    n = 0
    while not stop.is_set():
        if n % 10 == 0: sock.sendto(hb(), ('127.0.0.1', 14550))
        n += 1
        try: pkt, _ = sock.recvfrom(2048)
        except socket.timeout: continue
        if pkt[0] == 0xFD and len(pkt) >= 10: msgid = pkt[7] | (pkt[8] << 8) | (pkt[9] << 16); payload = pkt[10:10 + pkt[1]]
        elif pkt[0] == 0xFE and len(pkt) >= 6: msgid = pkt[5]; payload = pkt[6:6 + pkt[1]]
        else: continue
        if msgid in (148, 0) and len(payload) >= 9 and msgid not in got: got[msgid] = payload
threading.Thread(target=sniff, daemon=True).start()
cmd = rospy.ServiceProxy('/mavros/cmd/command', CommandLong); rospy.wait_for_service('/mavros/cmd/command', timeout=5)
time.sleep(2.0)
print('REQUEST_AUTOPILOT_CAPABILITIES ->', cmd(broadcast=False, command=520, confirmation=0, param1=1.0, param2=0, param3=0, param4=0, param5=0, param6=0, param7=0).result)
time.sleep(3.0); stop.set(); time.sleep(0.4)
p = got.get(148)
if p:
    cap, fl, vc = struct.unpack('<I', p[0:4])[0], struct.unpack('<I', p[4:8])[0], struct.unpack('<I', p[8:12])[0]
    print('AUTOPILOT_VERSION: flight_version=0x%08X (%d.%d.%d type %d) vendor_id=0x%08X uid=0x%08X' % (fl, fl >> 24, (fl >> 16) & 0xFF, (fl >> 8) & 0xFF, fl & 0xFF, vc, cap))
    print('  git_hash:', p[12:20].hex(), ' git_hash_unclean:', p[20] if len(p) > 20 else '?')
    print('  capabilities=0x%016X' % struct.unpack('<Q', p[24:32])[0] if len(p) >= 32 else '')
else: print('AUTOPILOT_VERSION not seen (captured msgids: %s)' % list(got))
h = got.get(0)
if h: print('HEARTBEAT: type=%d autopilot=%d base_mode=0x%02X system_status=%d version=%d' % (h[4], h[5], h[6], h[7], h[8]))
EOF
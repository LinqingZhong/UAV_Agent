#!/bin/bash
source /opt/ros/noetic/setup.bash; source /home/visbot/ros_ws/devel/setup.bash; export ROS_MASTER_URI=http://localhost:11311
/usr/bin/python3 - <<'EOF' 2>&1 | grep -v '^\['
import socket, struct, time, threading, collections, rospy
from mavros_msgs.srv import CommandLong, SetMode
NAMES = {"commander_preflight_warning": "01AE11DA", "check_gyro_not_calibrated": "01143D71", "commander_armed_by": "0190CAF3", "check_distance_sensor_missing": "01D9009D", "commander_kill_sw_disengaged": "01FE8E9F", "commander_dl_regained": "01D93424", "check_missing_cpuload": "018D6685", "commander_disarmed_by": "01F46777", "check_estimator_high_accel_bias": "013723BC", "check_failure_detector_roll": "01824B11", "commander_ctrl_high_latency_failed": "01FD2A87", "check_high_wind_warning": "015761F0", "check_failure_detector_imbalanced_prop": "014A6C28", "commander_rc_override": "011AA6BE", "check_modes_mission": "0105C2D9", "check_battery_fault": "01EE1342", "check_system_vtol_in_transition": "01CE6C4F", "check_modes_attitude": "019F748F", "check_estimator_high_gyro_bias": "018E0455", "check_baro_missing": "014DC0A9", "check_estimator_gps_vert_pos_drift_too_high": "01AF6FD6", "check_modes_local_alt": "01C1A1EC", "check_mag_missing": "01EAD058", "check_avionics_power_redundancy": "01220668", "check_estimator_vel_est_err": "01B6B501", "check_system_usb_connected": "0174EA48", "check_rc_dl_no_dllink": "0167C97B", "check_gyro_missing": "01367450", "check_estimator_gps_generic": "011FDCB7", "check_man_control_landing_gear_up": "01F68F4C", "check_escs_offline": "01DE429E", "commander_max_flight_time_warning_minutes": "0168FD74", "check_estimator_hgt_est_err": "0189C3F5", "check_failure_detector_alt": "014569A5", "commander_kill_sw_engaged": "01AC47C3", "check_estimator_hor_vel_not_stable": "0187D640", "commander_high_latency_lost": "0137A1DA", "check_avionics_power_low": "01197CDF", "check_gyro_no_data": "01AF2538", "commander_arm_denied_resolve_failures": "0102089D", "check_estimator_gps_hor_pos_drift_too_high": "01573CCC", "check_estimator_gps_num_sats_too_low": "01C7CE3A", "check_failure_detector_ext": "014107BD", "check_battery_rem_flight_time_low": "0122016A", "check_modes_local_pos": "01D31BB9", "commander_arm_denied_throttle_center": "011AB045", "check_avionics_power_high": "01E94DF3", "check_modes_global_pos": "0198C273", "commander_arm_denied_throttle_high": "0159A420", "commander_calib_rc_off": "0199B217", "commander_esc_calibration_denied": "014DF13A", "commander_parachute_regained": "01686BA5", "commander_max_flight_time_warning_seconds": "0175B5BC", "commander_rtl": "01352CE4", "commander_mission_start_denied_no_mission": "016BD68A", "check_cpuload_too_high": "0110288C", "check_estimator_gnss_fusion_stopped": "01E04AA7", "check_estimator_gps_spoofing_indicated": "01EAF993", "check_wind_too_high": "01AE2860", "commander_modeswitch_not_avail": "01A04397", "check_estimator_low_position_accuracy": "01A73D05", "check_estimator_vert_vel_not_stable": "018BF108", "check_system_vtol_in_fw_mode": "01D8AF47", "check_accel_missing": "017D8BFF", "check_airspeed_no_data": "0190DC80", "check_estimator_gps_vert_pos_err_too_high": "0107DFDE", "check_battery_unhealthy": "01CB9E5A", "check_airspeed_invalid": "0146D933", "check_failure_detector_arm_esc": "01F0FC16", "check_estimator_missing_data": "015C61C2", "check_modes_offboard_signal": "012F1DC7", "check_system_no_home_pos": "01630CE4", "check_estimator_gnss_fusion_started": "01E95843", "check_failure_detector_pitch": "01FF83FC", "commander_low_bat_shutdown_failed": "0159387D", "commander_unsupported_arm_disarm_param": "01253B9D", "check_baro_no_data": "0130A9ED", "check_estimator_gps_fix_too_low": "01BCBE91", "check_battery_low": "014D0DA4", "check_estimator_mag_fault": "0136FB09", "commander_landing_detected": "019638AC", "check_mission_failure": "01C3660B", "check_estimator_gps_vert_speed_drift_too_high": "01641231", "check_hardfault_present": "0143DF5B", "commander_arm_denied_not_manual": "01BD84FF", "check_system_safety_button": "01043931", "check_system_no_global_pos": "01BB5124", "check_flight_time_limit": "01DF758A", "check_battery_mode": "0155CD45", "check_avionics_power_missing": "0178ABED", "check_system_flight_term_active": "01C2A00A", "commander_calib_rc_on": "0160E2F3", "check_estimator_yaw_est_err": "019231E9", "commander_rc_regained": "010AE2BD", "commander_gcs_lost": "01A4B458", "check_battery_disconnected": "01864541", "commander_low_bat_shutdown": "01EE1647", "check_man_control_rtl_engaged": "01784E59", "check_estimator_gps_hor_speed_drift_too_high": "014BEA7B", "check_missing_system_power": "016E167A", "check_estimator_gps_not_fusing": "01929C22", "commander_rc_lost": "0155CD44", "check_parachute_missing": "01F39DF4", "check_escs_fault": "016A0689", "check_mag_no_data": "0161D170", "commander_mission_comp_lost": "01A9B99D", "check_imu_accel_inconsistent": "012EB534", "check_accel_not_calibrated": "015314F8", "commander_landing_prec_land": "017ECDBC", "check_estimator_nav_failure": "017E41B5", "check_system_arm_auth_failed": "01570AA1", "check_estimator_gps_hor_pos_err_too_high": "011002BC", "commander_disarming_denied_not_landed": "017C97C5", "check_mag_not_calibrated": "01FF12F9", "check_parachute_unhealthy": "01CC0AF8", "commander_landing_current_pos": "0132B2DE", "check_mag_fault": "015F7D7C", "check_modes_angular_velocity": "01932569", "check_modes_manual_control": "0106ED29", "commander_transition_denied": "01C4F25D", "check_estimator_gps_multiple_spoofing_indicated": "01841E62", "check_vtol_fixed_wing_system_failure": "01E7A3FF", "check_system_avoidance_not_ready": "01C6A022", "commander_open_drone_id_regained": "0132CCC5", "check_estimator_gps_speed_acc_too_low": "01A2F18F", "check_estimator_gnss_fault": "019810FB", "check_man_control_kill_engaged": "018A84D9", "check_modes_cannot_takeoff": "011C8F61", "check_missing_fmu_sdcard": "01A7CA6D", "check_mag_sys_has_mag_missing": "015AAFC1", "commander_unsupported_auto_mode": "012F2F05", "check_mag_consistency": "0150788C", "commander_open_drone_id_lost": "01F5C14C", "commander_arm_denied_calibrating": "011F87D3", "check_estimator_pos_est_err": "016A17A8", "check_airspeed_too_high": "011B82F3", "check_failure_detector_motor": "010A2B6F", "check_escs_telem_missing": "018C4019", "check_gf_violation": "01C85DD9", "check_modes_home_position": "01013630", "check_accel_no_data": "01F7A68F", "commander_preflight_fail": "0102B766", "check_imu_gyro_inconsistent": "0125DEB1", "check_estimator_mag_interference": "01EFC45F", "commander_onboard_ctrl_regained": "01A3870B", "check_estimator_hgt_not_stable": "019303EE", "check_distance_sensor_invalid": "01826186", "check_estimator_gps_pdop_too_high": "019B9FC1", "commander_takeoff_detected": "01414569", "check_estimator_gps_jamming_critical": "01C30301", "check_estimator_heading_not_stable": "01FDF2ED", "check_gf_no_home": "0101E57D"}
NAMES = {int(v, 16): k for k, v in NAMES.items()}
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
rospy.init_node('gcs_sniff', disable_signals=True)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.bind(('127.0.0.1', 14557)); sock.settimeout(0.5)
events = []; hbs = set(); counts = collections.Counter(); t0 = time.time()
def parse(pkt):
    if len(pkt) >= 8 and pkt[0] == 0xFD and len(pkt) >= 10:
        return pkt[7] | (pkt[8] << 8) | (pkt[9] << 16), pkt[10:10 + pkt[1]], pkt[5], pkt[6]
    if len(pkt) >= 8 and pkt[0] == 0xFE:
        return pkt[5], pkt[6:6 + pkt[1]], pkt[3], pkt[4]
    return None
def sniff():
    n = 0
    while time.time() - t0 < 15.0:
        if n % 10 == 0: sock.sendto(hb(), ('127.0.0.1', 14550))
        n += 1
        try: pkt, _ = sock.recvfrom(2048)
        except socket.timeout: continue
        p = parse(pkt)
        if not p: counts['bad'] += 1; continue
        msgid, payload, sysid, compid = p; counts[msgid] += 1
        t = round(time.time() - t0, 2)
        if msgid == 410 and len(payload) >= 13:
            events.append((t, struct.unpack('<I', payload[4:8])[0], payload[12], payload[13:53], struct.unpack('<H', payload[8:10])[0]))
        elif msgid == 0 and len(payload) >= 9:
            hbs.add((sysid, compid, payload[4], payload[6], payload[7]))
threading.Thread(target=sniff, daemon=True).start()
cmd = rospy.ServiceProxy('/mavros/cmd/command', CommandLong); sm = rospy.ServiceProxy('/mavros/set_mode', SetMode)
rospy.wait_for_service('/mavros/cmd/command', timeout=5)
time.sleep(3.0)
print('t=3  harmless ARM_DISARM param1=2 ->', cmd(broadcast=False, command=400, confirmation=0, param1=2.0, param2=0, param3=0, param4=0, param5=0, param6=0, param7=0).result)
time.sleep(2.5)
print('t=5.5 set_mode OFFBOARD ->', sm(custom_mode='OFFBOARD').mode_sent); time.sleep(0.5)
r = cmd(broadcast=False, command=400, confirmation=0, param1=1.0, param2=0, param3=0, param4=0, param5=0, param6=0, param7=0)
print('t=6 ARM -> success=%s result=%s' % (r.success, r.result))
time.sleep(3.5)
print('t=9.5 set_mode POSCTL ->', sm(custom_mode='POSCTL').mode_sent)
time.sleep(5.5)
print('heartbeats (sysid, compid, type, base_mode, system_status):', sorted(hbs))
print('EVENT count:', len(events))
for t, eid, lv, args, seq in events:
    print('  t=%5.2f id=%08X seq=%d lv=0x%02x %-42s args=%s' % (t, eid, seq, lv, NAMES.get(eid, '?'), args[:12].hex()))
EOF
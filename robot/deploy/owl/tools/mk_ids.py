import re, glob, json
def fnv1a(s):
    h = 0x811c9dc5
    for ch in s.encode():
        h = ((h ^ ch) * 0x1000193) & 0xFFFFFFFF
    return h
names = set()
for f in glob.glob('checks/*.cpp') + ['Commander_114.cpp', 'asm.cpp']:
    names |= set(re.findall(r'events::ID\("([^"]+)"\)', open(f, encoding='utf-8', errors='replace').read()))
# extra names that may show up (main-branch style / reporter)
names |= {'commander_arm_denied_resolve_failures','commander_arm_denied_calibrating','commander_preflight_fail','commander_preflight_warning'}
m = {n: '%08X' % ((fnv1a(n) & 0xFFFFFF) | 0x01000000) for n in names}
json.dump(m, open('event_ids.json', 'w'))
print(len(m), 'names'); 
for n in ['commander_unsupported_arm_disarm_param','commander_transition_denied','check_missing_fmu_sdcard','check_system_usb_connected','check_system_safety_button','check_rc_dl_no_dllink','check_modes_manual_control','check_system_arm_auth_failed','check_system_no_home_pos','check_man_control_kill_engaged','check_modes_offboard_signal','check_modes_local_pos']:
    print('%-40s %s' % (n, m.get(n)))

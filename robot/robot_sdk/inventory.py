"""Device inventory shared by the console and headless mission clients."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .fleet_transport import FleetError, WifiInventory, adapter_mac, interface_index

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'fleet.json'


def configuration(path):
    with path.open(encoding='utf-8') as source:
        return json.load(source)


def resolve_config_path(path):
    if path == Path(DEFAULT_CONFIG.name) and Path.cwd().resolve() == DEFAULT_CONFIG.parent.parent:
        if not path.exists() and not path.is_symlink():
            return DEFAULT_CONFIG
    return path.resolve()


def inventory(path):
    return configuration(path)['devices']


def validated_specs(specs, protected_interfaces=(), protected_interface_macs=()):
    devices = {}
    auto_devices = {}
    endpoints = set()
    interfaces = set()
    protected = {name.strip().casefold() for name in protected_interfaces}
    reserved_aliases = protected.copy()
    reserved_indexes = set()
    protected_macs = {adapter_mac(mac) for mac in protected_interface_macs}
    if any(not re.fullmatch(r'[0-9A-F]{12}', mac) for mac in protected_macs):
        raise FleetError('protected_interface_macs 包含无效的 MAC 地址')
    protected_indexes = None
    for spec in specs:
        name = spec['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', name) or name in devices:
            raise FleetError(f'设备 ID 无效或重复 · {name}')
        devices[name] = spec
        if spec.get('provider', 'owl') != 'owl':
            continue
        alias = spec.get('interface', '').strip().casefold()
        index = spec.get('interface_index')
        automatic = spec.get('auto_interface', False)
        if type(automatic) is not bool:
            raise FleetError(f'auto_interface 应为布尔值 · {name}')
        if automatic:
            ssid = spec.get('ssid')
            if not isinstance(ssid, str) or not ssid.strip() or ssid in auto_devices.values():
                raise FleetError(f'自动网卡选择需要有效且唯一的热点 SSID · {name}')
            if alias or index is not None:
                raise FleetError(f'自动网卡选择不能与显式网卡绑定同时使用 · {name}')
            auto_devices[name] = ssid
            continue
        endpoint = (spec.get('host', '192.168.2.20'), spec.get('ssh_port', 22), alias or index)
        if not alias and index and protected_indexes is None:
            protected_indexes = {interface_index(name, None) for name in protected_interfaces}
        if alias in protected or (not alias and index and index in protected_indexes):
            raise FleetError(f'设备 {name} 使用了保留的上网网卡')
        if endpoint in endpoints or (endpoint[2] and endpoint[2] in interfaces):
            raise FleetError(f'SSH 路由或网卡配置重复 · {name}')
        endpoints.add(endpoint)
        if endpoint[2]:
            interfaces.add(endpoint[2])
            if alias:
                reserved_aliases.add(alias)
            else:
                reserved_indexes.add(index)
    if auto_devices or protected_macs:
        wifi = WifiInventory(auto_devices, reserved_aliases, reserved_indexes, protected_macs)
        for name, spec in devices.items():
            if spec.get('provider', 'owl') == 'owl':
                devices[name] = {**spec, '_wifi_inventory': wifi}
    return devices

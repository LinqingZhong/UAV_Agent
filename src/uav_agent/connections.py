"""Device connections shared by the mission runner and read-only map diagnostics."""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f'missing environment variable {name}')
    return value


def fleet_specs(path: Path | None) -> dict:
    from robot_sdk.inventory import DEFAULT_CONFIG, configuration, validated_specs

    fleet = configuration(path or DEFAULT_CONFIG)
    return validated_specs(
        fleet['devices'], fleet.get('protected_interfaces', ()), fleet.get('protected_interface_macs', ())
    )


def sdk_endpoint(
    raw: dict, fleet_specs: dict, connections: ExitStack, *, execute: bool = False
) -> tuple[str, int, str]:
    if 'host' in raw:
        return raw['host'], int(raw.get('port', 8801)), require_env(raw['token_env'])

    from robot_sdk.fleet_transport import FleetError, HttpLink, OwlLink

    device = raw['id'].strip()
    if 'port' in raw or 'token_env' in raw:
        raise ValueError(f'{device}: port and token_env require a direct SDK host')
    spec = fleet_specs.get(device)
    if spec is None:
        raise ValueError(f'{device}: device not found in the fleet inventory')
    provider = spec.get('provider', 'owl')
    if provider == 'owl':
        link = OwlLink(spec)
        connections.callback(link.close)
        try:
            link.open(associate=False)
            if not link.installed:
                raise FleetError('start the deployed SDK for this device in the fleet console first')
            if execute:
                link.hold_sdk()
            if not link.is_running():
                raise FleetError('start the deployed SDK for this device in the fleet console first')
        except FleetError as exc:
            raise FleetError(f'{device} · {exc}') from exc
    elif provider == 'go2':
        from robot_sdk.go2.link import Go2Link

        if raw.get('kind') != 'go2':
            raise ValueError('Go2 connections require a Go2 profile')
        link = Go2Link(spec)
        connections.callback(link.close)
        link.open()
    elif provider == 'http':
        link = HttpLink(spec)
        connections.callback(link.close)
        link.open()
    else:
        raise ValueError(f'{device}: unsupported fleet provider {provider}')
    return link.host, link.port, link.token

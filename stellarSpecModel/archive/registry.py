"""Adapter registry: the single place where archive names are resolved."""

from __future__ import annotations

from ..excepts import UnknownArchiveError

_ADAPTERS: dict[str, object] = {}


def _load():
    if _ADAPTERS:
        return _ADAPTERS
    from .apogee import ApogeeAdapter
    from .bosz import BOSZ2024Adapter
    from .btsettl import BTSettlAdapter
    from .phoenix import PhoenixAdapter

    for adapter_class in (BOSZ2024Adapter, PhoenixAdapter, BTSettlAdapter, ApogeeAdapter):
        adapter = adapter_class()
        _ADAPTERS[adapter.spec.name] = adapter
    return _ADAPTERS


def get_adapter(name: str):
    adapters = _load()
    key = str(name).strip().lower()
    aliases = {
        'bosz': 'bosz2024',
        'bosz-2024': 'bosz2024',
        'phoenix-aces': 'phoenix',
        'bt-settl': 'btsettl',
        'bt_settl': 'btsettl',
        'sdss': 'apogee',
        'apogee-marcs': 'apogee',
    }
    key = aliases.get(key, key)
    if key not in adapters:
        raise UnknownArchiveError(
            f"Unknown archive {name!r}. Available: {sorted(adapters)}"
        )
    return adapters[key]


def list_archives() -> list:
    return [adapter.spec for adapter in _load().values()]


def describe_archive(name: str) -> dict:
    adapter = get_adapter(name)
    spec = adapter.spec
    return {
        'spec': spec,
        'parameter_space': adapter.parameter_space(),
        'help': getattr(adapter, 'help_text', ''),
    }

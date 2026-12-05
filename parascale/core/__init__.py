# -*- coding: utf-8 -*-
# @Time : 2026/6/10 下午3:15
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Core runtime abstractions shared by ParaScale training and inference."""

from importlib import import_module as _import_module

_EXPORTS = {
    "DeviceBackend": ".device",
    "CpuDeviceBackend": ".device",
    "NvidiaDeviceBackend": ".device",
    "AscendDeviceBackend": ".device",
    "CollectiveBackend": ".distributed",
    "MockCollectiveBackend": ".distributed",
    "TorchDistributedCollectiveBackend": ".distributed",
    "DeviceSpec": ".cluster",
    "NodeSpec": ".cluster",
    "ClusterTopology": ".cluster",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(_import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

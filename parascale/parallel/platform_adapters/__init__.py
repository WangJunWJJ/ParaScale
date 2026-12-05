# -*- coding: utf-8 -*-
# @Time : 2026/12/01 上午9:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Built-in stage platform policies; no registration or plugin discovery.

Each adapter module implements this interface:

* backend: str -- required process-group backend.
* metric_dtype: str -- Torch dtype attribute for collective metrics.
* use_device_id: bool -- whether process-group initialization takes device_id.
* rng_key: str -- existing accelerator RNG checkpoint payload key.
* validate(torch, config, precision) -> None -- qualify the runtime/layout before
  device selection, process-group initialization, or model loading.
* synchronize(torch, device) -> None -- synchronize only the selected device.
* runtime_identity() -> dict[str, str] -- extra checkpoint runtime identity.
* require_operation(operation: str) -> None -- reject unsupported operations.

Only the NPU adapter may lazily import torch_npu. CPU supplies test helpers but
validate always rejects training. DTensor version-specific machinery stays shared
in parallel.platform rather than being duplicated across adapters.
"""

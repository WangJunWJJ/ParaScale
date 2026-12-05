# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午1:21
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""State-only model reconstruction signatures shared by compression workflows."""

import torch
from torch import nn

from .model_transform import validate_serialization_hooks

_VOLATILE_CONFIG_FIELDS = {
    "_name_or_path",
    "name_or_path",
    "_commit_hash",
    "transformers_version",
    "torch_dtype",
    "dtype",
    "device",
    "device_map",
    "_attn_implementation",
    "_attn_implementation_internal",
    "_attn_implementation_autoset",
    "_from_model_config",
}


def _normalize_semantics(value):
    """Produce checkpoint-safe config values, excluding deployment metadata."""
    if isinstance(value, dict):
        return {
            str(key): _normalize_semantics(item)
            for key, item in value.items()
            if key not in _VOLATILE_CONFIG_FIELDS
        }
    if isinstance(value, (tuple, list)):
        return [_normalize_semantics(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    raise ValueError(
        f"unsupported inference configuration value: {type(value).__name__}"
    )


def signature(model):
    """Describe topology, shapes, PyTorch constants, and normalized HF configs.

    Arbitrary custom forward behavior cannot be inferred from a state dictionary.
    Models exposing a config.to_dict() include that semantic contract as well.
    """
    validate_serialization_hooks(model)
    modules = []
    for name, module in model.named_modules():
        entry = {
            "name": name,
            "type": type(module).__module__ + "." + type(module).__qualname__,
        }
        attributes = set(getattr(module, "__constants__", ()))
        attributes.update(
            attr
            for attr in (
                "eps",
                "variance_epsilon",
                "stride",
                "padding",
                "dilation",
                "groups",
                "padding_mode",
                "kernel_size",
                "ceil_mode",
                "count_include_pad",
                "divisor_override",
                "output_size",
                "normalized_shape",
                "num_groups",
            )
            if hasattr(module, attr)
        )
        entry["semantics"] = {
            attr: _normalize_semantics(getattr(module, attr))
            for attr in sorted(attributes)
            if hasattr(module, attr)
            and not isinstance(getattr(module, attr), (torch.Tensor, nn.Module))
        }
        config = getattr(module, "config", None)
        if callable(getattr(config, "to_dict", None)):
            entry["config"] = _normalize_semantics(config.to_dict())
        modules.append(entry)
    return {
        "modules": modules,
        "state": {
            name: list(value.shape) for name, value in model.state_dict().items()
        },
    }

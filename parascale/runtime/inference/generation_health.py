# -*- coding: utf-8 -*-
# @Time : 2026/12/1 下午12:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com
"""Deferred numerical validation for the product's neutral greedy generation."""

import torch
from transformers import LogitsProcessor


class GenerationHealth(LogitsProcessor):
    """Observe unmasked logits without changing scores or reading device scalars.

    Use a fresh instance per generate call as the only custom processor in the
    product's neutral greedy policy. HF may prepend a minimum-length processor
    whose threshold is already met with min_new_tokens=0. Diagnostic mask
    processors are outside this contract. Validation is deferred, not early stop.
    """

    def __init__(self):
        self.magnitude = None
        self.steps = 0

    def __call__(self, input_ids, scores):
        # Infinity norm cannot overflow on finite logits. Maximum preserves NaN
        # and infinity across steps without per-token elementwise finite masks.
        magnitude = torch.linalg.vector_norm(scores, ord=float("inf"))
        if self.magnitude is None:
            self.magnitude = magnitude
        else:
            self.magnitude = torch.maximum(self.magnitude, magnitude)
        self.steps += 1
        return scores

    def finish(self):
        """Reject a bypass or invalid logits before publishing generated output.

        A completed call performs one host scalar read, regardless of length.
        """
        if self.steps == 0:
            raise RuntimeError("generation health check received no logits")
        if not torch.isfinite(self.magnitude).item():
            raise FloatingPointError("nonfinite generation logits")

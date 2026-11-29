# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午11:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Decode YOLO-World output for model-independent detection postprocessing."""

from __future__ import annotations

from typing import Any

from parascale.runtime.inference.postprocess import DetectionPostprocessor


def postprocess_yolo_prediction(
    prediction: Any,
    processor: DetectionPostprocessor,
    *,
    layout: str = "BCN",
) -> dict[str, Any]:
    """Decode xywh plus class probabilities and apply per-image filtering/NMS.

    Accept a tensor or the first tensor of an inference tuple/list. Layout
    is explicitly BCN (batch, channels, candidates) or BNC, with channels
    containing four decoded xywh coordinates followed by class scores.
    Objectness-based heads and post-NMS exports require separate adapters.
    Invalid containers, ranks, layouts or missing classes raise TypeError
    or ValueError before invoking the generic postprocessor.
    """
    import torch

    if layout not in {"BCN", "BNC"}:
        raise ValueError("YOLO prediction layout must be BCN or BNC")
    if isinstance(prediction, (tuple, list)):
        if not prediction:
            raise ValueError("YOLO prediction container must not be empty")
        prediction = prediction[0]
    if not isinstance(prediction, torch.Tensor):
        raise TypeError("YOLO prediction must be a torch tensor")
    if prediction.ndim != 3:
        raise ValueError(
            f"expected YOLO prediction with 3 dimensions, got {prediction.shape}"
        )
    rows = prediction.transpose(1, 2) if layout == "BCN" else prediction
    if rows.shape[-1] < 5:
        raise ValueError("YOLO prediction requires xywh and at least one class score")
    centers = rows[..., :2]
    half_size = rows[..., 2:4] / 2.0
    boxes = torch.cat((centers - half_size, centers + half_size), dim=-1)
    scores, class_ids = rows[..., 4:].max(dim=-1)
    return processor.from_batch_boxes_scores(boxes, scores, class_ids)

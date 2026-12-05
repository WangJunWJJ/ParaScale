# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午11:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Normalized batch postprocessing is independent of model output formats."""

import inspect

import pytest

from parascale.runtime.inference import postprocess
from parascale.runtime.inference.postprocess import (
    DetectionPostprocessConfig,
    DetectionPostprocessor,
)


def test_runtime_does_not_decode_yolo_heads():
    assert not hasattr(DetectionPostprocessor, "from_yolo_prediction")
    assert "yolo" not in inspect.getsource(postprocess).lower()


@pytest.mark.parametrize("mode", ["device", "async_cpu"])
def test_generic_batch_keeps_image_indices_and_empty_images(mode):
    processor = DetectionPostprocessor(DetectionPostprocessConfig(mode=mode))
    result = processor.from_batch_boxes_scores(
        [[[0, 0, 10, 10]], [], [[1, 1, 2, 2]]],
        [[0.9], [], [0.8]],
        [[2], [], [1]],
    )
    assert [box["image_index"] for box in result["boxes"]] == [0, 2]
    assert [box["class_id"] for box in result["boxes"]] == [2, 1]
    assert result["num_boxes"] == 2
    assert result["postprocess"]["backend"] == (
        "python" if mode == "device" else "async_cpu"
    )
    empty = processor.from_batch_boxes_scores([], [], [])
    assert empty["boxes"] == []
    assert empty["postprocess"] == result["postprocess"]


def test_generic_batch_rejects_mismatched_batch_sizes():
    with pytest.raises(ValueError, match="batch"):
        DetectionPostprocessor().from_batch_boxes_scores([[]], [], [[]])


@pytest.mark.parametrize("mode", ["device", "async_cpu"])
@pytest.mark.parametrize("scores,class_ids", [([], [1]), ([0.9], [])])
def test_per_image_candidate_counts_must_match(mode, scores, class_ids):
    processor = DetectionPostprocessor(DetectionPostprocessConfig(mode=mode))
    boxes = [[0, 0, 10, 10]]
    with pytest.raises(ValueError, match="candidate"):
        processor.from_boxes_scores(boxes, scores, class_ids)
    with pytest.raises(ValueError, match="candidate"):
        processor.from_batch_boxes_scores([boxes], [scores], [class_ids])

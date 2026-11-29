# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午11:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""YOLO head decoding stays in the adapter, with explicit tensor layouts."""

from types import SimpleNamespace

import pytest

from parascale.runtime.inference.postprocess import (
    DetectionPostprocessConfig,
    DetectionPostprocessor,
)
from parascale.workloads import inference

torch = pytest.importorskip("torch")


def _postprocess(prediction, *, layout="BCN", mode="device", **config):
    assert hasattr(inference, "postprocess_yolo_prediction")
    return inference.postprocess_yolo_prediction(
        prediction,
        DetectionPostprocessor(DetectionPostprocessConfig(mode=mode, **config)),
        layout=layout,
    )


@pytest.mark.parametrize("layout", ["BCN", "BNC"])
@pytest.mark.parametrize("wrapper", ["tensor", "tuple", "list"])
@pytest.mark.parametrize("mode", ["device", "async_cpu"])
def test_yolo_layouts_wrappers_and_nms_preserve_results(layout, wrapper, mode):
    rows = torch.zeros((2, 8, 6))
    rows[0, :3] = torch.tensor([
        [5, 5, 10, 10, 0.9, 0.1],
        [5, 5, 10, 10, 0.8, 0.1],
        [5, 5, 10, 10, 0.1, 0.7],
    ])
    rows[1, 0] = torch.tensor([25, 25, 10, 10, 0.6, 0.1])
    prediction = rows.transpose(1, 2) if layout == "BCN" else rows
    before = prediction.clone()
    if wrapper == "tuple":
        prediction = (prediction, {"features": "unused"})
    elif wrapper == "list":
        prediction = [prediction]
    result = _postprocess(prediction, layout=layout, mode=mode)
    assert result["num_boxes"] == 3
    assert [box["image_index"] for box in result["boxes"]] == [0, 0, 1]
    assert [box["class_id"] for box in result["boxes"]] == [0, 1, 0]
    assert [box["score"] for box in result["boxes"]] == pytest.approx([0.9, 0.7, 0.6])
    assert [box["xyxy"] for box in result["boxes"]] == [
        [0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30],
    ]
    assert result["postprocess"] == {
        "backend": "torch" if mode == "device" else "async_cpu",
        "nms_backend": "torch" if mode == "device" else "python",
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "max_detections": 300,
    }
    actual = prediction if wrapper == "tensor" else prediction[0]
    assert torch.equal(actual, before)


@pytest.mark.parametrize("layout", ["BCN", "BNC"])
@pytest.mark.parametrize("candidates", [0, 1, 6])
def test_layout_does_not_depend_on_candidate_count(layout, candidates):
    rows = torch.zeros((1, candidates, 6))
    if candidates:
        rows[0, 0] = torch.tensor([5, 5, 10, 10, 0.8, 0.1])
    prediction = rows.transpose(1, 2) if layout == "BCN" else rows
    result = _postprocess(prediction, layout=layout)
    assert result["num_boxes"] == int(candidates > 0)
    if candidates:
        assert result["boxes"][0]["xyxy"] == [0, 0, 10, 10]


@pytest.mark.parametrize("shape", [(0, 6, 8), (2, 6, 0)])
@pytest.mark.parametrize("mode", ["device", "async_cpu"])
def test_empty_batches_and_predictions(shape, mode):
    result = _postprocess(torch.empty(shape), mode=mode)
    assert result["boxes"] == []
    assert result["num_boxes"] == 0
    assert result["postprocess"]["backend"] == (
        "torch" if mode == "device" else "async_cpu"
    )


@pytest.mark.parametrize("layout", ["BCN", "BNC"])
def test_single_class_and_per_image_limit(layout):
    rows = torch.tensor([[[5, 5, 10, 10, 0.9], [25, 25, 10, 10, 0.8]]])
    prediction = rows.transpose(1, 2) if layout == "BCN" else rows
    result = _postprocess(prediction, layout=layout, max_detections=1)
    assert result["num_boxes"] == 1
    assert result["boxes"][0]["score"] == pytest.approx(0.9)


@pytest.mark.parametrize("prediction,layout,error,match", [
    ([], "BCN", ValueError, "empty"),
    ((), "BCN", ValueError, "empty"),
    (None, "BCN", TypeError, "tensor"),
    (torch.zeros(1, 6), "BCN", ValueError, "3 dimensions"),
    (torch.zeros(1, 4, 8), "BCN", ValueError, "class"),
    (torch.zeros(1, 8, 4), "BNC", ValueError, "class"),
    (torch.zeros(1, 6, 8), "auto", ValueError, "layout"),
])
def test_invalid_predictions_fail_at_adapter_boundary(prediction, layout, error, match):
    with pytest.raises(error, match=match):
        _postprocess(prediction, layout=layout)


def test_real_yolo_adapter_uses_channel_first_contract(monkeypatch):
    prediction = torch.tensor([[[5], [5], [10], [10], [0.9], [0.1]]])
    model = inference.UltralyticsYoloWorldInferenceModel("unused.pt")
    model._model = SimpleNamespace(model=lambda images: (prediction, []))
    monkeypatch.setattr(inference, "_images_to_tensor", lambda *a, **kw: None)
    result = model.detect({"images": []})
    assert result["num_boxes"] == 1
    assert result["boxes"][0]["xyxy"] == [0, 0, 10, 10]
    assert result["postprocess"]["path"] == "parascale"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["device", "async_cpu"])
def test_mixed_batch_reports_all_actual_backends(reverse, mode):
    boxes = [torch.tensor([[0, 0, 10, 10]]), []]
    scores = [torch.tensor([0.9]), []]
    class_ids = [torch.tensor([1]), []]
    if reverse:
        boxes.reverse()
        scores.reverse()
        class_ids.reverse()
    result = DetectionPostprocessor(
        DetectionPostprocessConfig(mode=mode)
    ).from_batch_boxes_scores(boxes, scores, class_ids)
    assert result["num_boxes"] == 1
    assert result["boxes"][0]["image_index"] == int(reverse)
    assert result["postprocess"]["backend"] == (
        "mixed" if mode == "device" else "async_cpu"
    )
    assert result["postprocess"]["nms_backend"] == (
        "mixed" if mode == "device" else "python"
    )

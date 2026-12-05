# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午11:06
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Real Ascend decode/NMS checks; CPU-only hosts skip at fixture setup.

The launcher owns ASCEND_RT_VISIBLE_DEVICES; npu:0 is the first visible device.
These synthetic correctness cases do not measure model inference throughput.
"""

import pytest


@pytest.fixture(scope="module")
def npu():
    torch = pytest.importorskip("torch", reason="NPU tests require PyTorch")
    pytest.importorskip("torch_npu", reason="Real NPU tests require torch_npu")
    if not torch.npu.is_available() or torch.npu.device_count() == 0:
        pytest.skip("Real NPU tests require a visible Ascend device")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    probe = torch.ones(1, device=device)
    assert probe.device.type == "npu", "CPU fallback is not NPU validation"
    torch.npu.synchronize()
    return torch, device


@pytest.fixture(params=["float32", "float16", "bfloat16"])
def precision(npu, request):
    torch, _ = npu
    tolerances = {"float32": 1e-5, "float16": 1e-3, "bfloat16": 1e-2}
    return getattr(torch, request.param), tolerances[request.param]


@pytest.fixture
def processor_factory(npu):
    from parascale.runtime.inference.postprocess import (
        DetectionPostprocessConfig,
        DetectionPostprocessor,
    )

    torch, device = npu

    class CheckedNpuProcessor(DetectionPostprocessor):
        batch_calls = 0
        tensor_image_calls = 0
        device_image_calls = 0

        def check_tensors(self, boxes, scores, class_ids):
            for tensor in (boxes, scores, class_ids):
                assert isinstance(tensor, torch.Tensor)
                assert tensor.device.type == "npu", "Unexpected CPU fallback"
                assert tensor.device.index == device.index
            assert boxes.dtype == self.expected_dtype
            assert scores.dtype == self.expected_dtype
            assert class_ids.dtype == torch.int64

        def from_batch_boxes_scores(self, boxes, scores, class_ids):
            self.batch_calls += 1
            if isinstance(boxes, torch.Tensor):
                # Also check the adapter's decoded outputs, including empty batches.
                self.check_tensors(boxes, scores, class_ids)
            return super().from_batch_boxes_scores(boxes, scores, class_ids)

        def from_boxes_scores(self, boxes, scores, class_ids, *, image_index=0):
            if isinstance(boxes, torch.Tensor):
                self.check_tensors(boxes, scores, class_ids)
                self.tensor_image_calls += 1
            return super().from_boxes_scores(
                boxes, scores, class_ids, image_index=image_index
            )

        def _from_boxes_scores_torch(self, boxes, scores, class_ids, image_index):
            self.check_tensors(boxes, scores, class_ids)
            self.device_image_calls += 1
            return super()._from_boxes_scores_torch(
                boxes, scores, class_ids, image_index
            )

    def make(mode, dtype, *, max_detections=300):
        processor = CheckedNpuProcessor(
            DetectionPostprocessConfig(mode=mode, max_detections=max_detections)
        )
        processor.expected_dtype = dtype
        return processor

    return make


def _assert_equivalent(actual, expected, tolerance):
    assert actual["num_boxes"] == expected["num_boxes"]
    assert len(actual["boxes"]) == len(expected["boxes"])
    for got, want in zip(actual["boxes"], expected["boxes"]):
        assert got["image_index"] == want["image_index"]
        assert got["class_id"] == want["class_id"]
        assert got["score"] == pytest.approx(
            want["score"], rel=tolerance, abs=tolerance
        )
        assert got["xyxy"] == pytest.approx(want["xyxy"], rel=tolerance, abs=tolerance)
    assert actual["postprocess"] == expected["postprocess"]


@pytest.mark.parametrize("layout", ["BCN", "BNC"])
@pytest.mark.parametrize("mode", ["device", "async_cpu"])
@pytest.mark.parametrize(
    "batch_size,candidates,expected_count",
    [(2, 0, 0), (2, 1, 2), (2, 4, 6), (0, 4, 0)],
    ids=["zero-candidates", "one-candidate", "few-candidates", "empty-batch"],
)
def test_npu_yolo_decode_matches_cpu(
    npu,
    precision,
    processor_factory,
    layout,
    mode,
    batch_size,
    candidates,
    expected_count,
):
    from parascale.runtime.inference.postprocess import (
        DetectionPostprocessConfig,
        DetectionPostprocessor,
    )
    from parascale.workloads.yolo_postprocess import postprocess_yolo_prediction

    torch, device = npu
    dtype, tolerance = precision
    # Unique scores and well-separated IoUs avoid precision-sensitive NMS ties.
    rows = (
        torch.tensor(
            [
                [5.125, 5.125, 10.0, 10.0, 0.91, 0.10],
                [5.125, 5.125, 10.0, 10.0, 0.81, 0.10],
                [5.125, 5.125, 10.0, 10.0, 0.10, 0.71],
                [25.125, 25.125, 10.0, 10.0, 0.61, 0.10],
            ],
            dtype=torch.float32,
        )[:candidates]
        .unsqueeze(0)
        .repeat(batch_size, 1, 1)
    )
    cpu_prediction = rows.transpose(1, 2) if layout == "BCN" else rows
    prediction = cpu_prediction.to(device=device, dtype=dtype)
    assert prediction.device.type == "npu"
    assert prediction.dtype == dtype
    before = prediction.cpu().clone()
    processor = processor_factory(mode, dtype)
    actual = postprocess_yolo_prediction(prediction, processor, layout=layout)
    torch.npu.synchronize()
    expected = postprocess_yolo_prediction(
        cpu_prediction,
        DetectionPostprocessor(DetectionPostprocessConfig(mode=mode)),
        layout=layout,
    )

    _assert_equivalent(actual, expected, tolerance)
    assert actual["num_boxes"] == expected_count
    assert processor.batch_calls == 1
    assert processor.tensor_image_calls == batch_size
    assert processor.device_image_calls == (batch_size if mode == "device" else 0)
    assert torch.equal(prediction.cpu(), before)


@pytest.mark.parametrize("mode", ["device", "async_cpu"])
@pytest.mark.parametrize("reverse", [False, True])
def test_npu_generic_mixed_batch_matches_cpu(
    npu,
    precision,
    processor_factory,
    mode,
    reverse,
):
    from parascale.runtime.inference.postprocess import (
        DetectionPostprocessConfig,
        DetectionPostprocessor,
    )

    torch, device = npu
    dtype, tolerance = precision
    cpu_boxes = torch.tensor(
        [
            [0.125, 0.125, 10.125, 10.125],
            [0.125, 0.125, 10.125, 10.125],
            [20.125, 20.125, 30.125, 30.125],
        ]
    )
    cpu_scores = torch.tensor([0.91, 0.81, 0.71])
    cpu_classes = torch.tensor([1, 1, 2], dtype=torch.int64)
    boxes = [
        cpu_boxes.to(device=device, dtype=dtype),
        cpu_boxes[:1].to(device=device, dtype=dtype),
        [],
    ]
    scores = [
        cpu_scores.to(device=device, dtype=dtype),
        cpu_scores[:1].to(device=device, dtype=dtype),
        [],
    ]
    classes = [cpu_classes.to(device), cpu_classes[:1].to(device), []]
    reference_boxes = [cpu_boxes, cpu_boxes[:1], []]
    reference_scores = [cpu_scores, cpu_scores[:1], []]
    reference_classes = [cpu_classes, cpu_classes[:1], []]
    if reverse:
        # Exercise both empty-last and empty-first metadata aggregation.
        for values in (
            boxes,
            scores,
            classes,
            reference_boxes,
            reference_scores,
            reference_classes,
        ):
            values.reverse()
    processor = processor_factory(mode, dtype, max_detections=1)
    actual = processor.from_batch_boxes_scores(boxes, scores, classes)
    torch.npu.synchronize()
    expected = DetectionPostprocessor(
        DetectionPostprocessConfig(mode=mode, max_detections=1)
    ).from_batch_boxes_scores(reference_boxes, reference_scores, reference_classes)

    _assert_equivalent(actual, expected, tolerance)
    assert actual["num_boxes"] == 2
    assert [box["image_index"] for box in actual["boxes"]] == (
        [1, 2] if reverse else [0, 1]
    )
    assert actual["postprocess"]["backend"] == (
        "mixed" if mode == "device" else "async_cpu"
    )
    assert actual["postprocess"]["nms_backend"] == (
        "mixed" if mode == "device" else "python"
    )
    assert processor.tensor_image_calls == 2
    assert processor.device_image_calls == (2 if mode == "device" else 0)

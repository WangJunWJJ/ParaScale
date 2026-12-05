# -*- coding: utf-8 -*-
# @Time : 2026/11/29 上午11:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""DataComp decode must retain preprocessing values without redundant RGB copies."""

import io

import pytest

from parascale.workloads.datacomp import _datacomp_entry_to_sample
from parascale.workloads.specs.clip import ClipContrastiveSpec

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")


def payload(mode):
    image = Image.new(mode, (43, 29))
    image.putdata([index % 251 for index in range(43 * 29)] if mode in {"L", "P"}
                  else [tuple((index * (c + 1)) % 251 for c in range(len(mode)))
                        for index in range(43 * 29)])
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
@pytest.mark.parametrize("size", [16, 47])
def test_decode_matches_existing_pixel_contract(mode, size):
    raw = payload(mode)
    with Image.open(io.BytesIO(raw)) as image:
        old = image.convert("RGB").resize((size, size))
        expected = torch.frombuffer(bytearray(old.tobytes()), dtype=torch.uint8)
        expected = expected.view(size, size, 3).permute(2, 0, 1).float() / 255.0
    sample = _datacomp_entry_to_sample(
        torch, "sample", {"image_bytes": raw, "text": "a test image"},
        ClipContrastiveSpec(image_size=size),
    )
    assert "wds_image_decode_error" not in sample["metadata"]
    torch.testing.assert_close(sample["pixel_values"], expected, rtol=0, atol=0)
    assert sample["metadata"]["original_width"] == 43
    assert sample["metadata"]["original_height"] == 29


def test_rgb_decode_does_not_copy_full_resolution_image(monkeypatch):
    raw = payload("RGB")
    original = Image.Image.convert

    def convert(image, mode=None, *args, **kwargs):
        assert not (image.mode == "RGB" and mode == "RGB"), "redundant RGB copy"
        return original(image, mode, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", convert)
    sample = _datacomp_entry_to_sample(
        torch, "sample", {"image_bytes": raw, "text": "test"}, ClipContrastiveSpec(),
    )
    assert "wds_image_decode_error" not in sample["metadata"]
    assert sample["pixel_values"].sum().item() > 0

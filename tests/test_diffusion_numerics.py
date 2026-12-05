# -*- coding: utf-8 -*-
# @Time : 2026/11/25 下午4:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Validate diagnostic trajectories before interpreting numerical differences."""

import pytest

np = pytest.importorskip("numpy")


def test_trace_comparison_reports_first_divergence():
    from tests.benchmarks.scripts.diagnose_diffusion_numerics import compare_traces

    left = np.zeros((3, 1, 4, 2, 2), dtype=np.float32)
    right = left.copy()
    right[1:] = 0.5
    result = compare_traces(left, right)
    assert result["first_nonidentical_step"] == 1
    assert result["steps"][1]["max_absolute_error"] == 0.5
    assert compare_traces(left, left)["first_nonidentical_step"] is None


@pytest.mark.parametrize("failure", ["shape", "nan", "empty"])
def test_trace_comparison_rejects_invalid_evidence(failure):
    from tests.benchmarks.scripts.diagnose_diffusion_numerics import compare_traces

    left = np.zeros((3, 1, 4, 2, 2), dtype=np.float32)
    right = left.copy()
    if failure == "shape":
        right = right[:2]
    elif failure == "nan":
        right[0] = np.nan
    else:
        left = right = left[:0]
    with pytest.raises(ValueError):
        compare_traces(left, right)


def test_graph_rejects_cpu_inputs():
    torch = pytest.importorskip("torch")
    from tests.benchmarks.scripts.diffusion_cuda_graph import GraphedUNet

    with pytest.raises(ValueError, match="CUDA"):
        GraphedUNet(torch.nn.Identity())(torch.zeros(1), torch.zeros(1), torch.zeros(1))


def test_graph_updates_inputs_and_preserves_previous_outputs():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from tests.benchmarks.scripts.diffusion_cuda_graph import GraphedUNet

    class Model(torch.nn.Module):
        def forward(self, sample, timestep, encoder_hidden_states, return_dict=False):
            return (sample + timestep + encoder_hidden_states,)

    graph = GraphedUNet(Model().cuda().eval())
    sample = torch.ones(2, device="cuda")
    with torch.inference_mode():
        first = graph(sample, sample, sample, return_dict=False)[0]
        second = graph(sample * 2, sample * 3, sample * 4, return_dict=False)[0]
        assert torch.equal(first, sample * 3)
        assert torch.equal(second, sample * 9)
        assert graph.capture_count == 1
        with pytest.raises(ValueError, match="signature"):
            graph(sample[:1], sample, sample, return_dict=False)
        with pytest.raises(ValueError, match="unsupported"):
            graph(sample, sample, sample, cross_attention_kwargs={"scale": 0.5})

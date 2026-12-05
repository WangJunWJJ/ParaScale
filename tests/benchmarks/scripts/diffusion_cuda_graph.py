# -*- coding: utf-8 -*-
# @Time : 2026/11/25 下午4:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Fixed-signature eager UNet CUDA Graph candidate, not a production adapter."""


class GraphedUNet:
    """Capture one inference signature and return independently owned outputs."""

    def __init__(self, module):
        self.module = module
        self.graph = None
        self.capture_count = 0

    def __getattr__(self, name):
        return getattr(self.module, name)

    def __call__(self, sample, timestep, encoder_hidden_states, **kwargs):
        import torch

        if (
            any(
                value is not None
                for key, value in kwargs.items()
                if key != "return_dict"
            )
            or kwargs.get("return_dict", False) is not False
        ):
            raise ValueError("Graph candidate received unsupported UNet options")
        inputs = (sample, timestep, encoder_hidden_states)
        if not all(
            isinstance(value, torch.Tensor) and value.is_cuda for value in inputs
        ):
            raise ValueError("Graph candidate requires CUDA tensor inputs")
        if torch.is_grad_enabled() or self.module.training:
            raise ValueError("Graph candidate requires eval and inference mode")
        signature = tuple(
            (value.shape, value.dtype, value.device, value.stride()) for value in inputs
        )
        if self.graph is None:
            self.signature = signature
            self.inputs = tuple(value.clone() for value in inputs)
            current = torch.cuda.current_stream(sample.device)
            stream = torch.cuda.Stream(device=sample.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.module(*self.inputs, return_dict=False)
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self.module(*self.inputs, return_dict=False)[0]
            current.wait_stream(stream)
            self.capture_count += 1
        elif signature != self.signature:
            raise ValueError("Graph input signature changed")
        for target, value in zip(self.inputs, inputs):
            target.copy_(value)
        self.graph.replay()
        return (self.output.clone(),)

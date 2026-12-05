# Ascend TinyLlama Native Parallel CLI

Real TinyLlama 1.1B training, held-out evaluation and rank-checkpoint resume use
the same product CLI as CUDA. Follow the complete
[shared acceptance workflow](../../acceptance/tinyllama_native_parallel/README.md)
after selecting a configuration below. No remote acceptance result is claimed
by these examples or their asset-free tests.

## Pinned Environment

Use Linux Ascend hardware with vendor-compatible driver, firmware, CANN and
HCCL already provisioned. The stage runtime requires **torch==2.7.1** and
**torch-npu==2.7.1.post4**; this recipe requires **transformers==4.51.3**.
Do not install `.[parallel]` or `.[training]`: those extras pin CUDA-side Torch
2.9.1. A generic `.[ascend]` installation alone does not enforce these pins.

For a vendor environment whose global Transformers differs (including 5.17),
install model dependencies into a new isolated target, without changing global
packages. From the repository root:

```bash
export PARASCALE_STAGE_DEPS=/data/parascale-deps-transformers4513
# Use a fresh target. A previously verified immutable target may be reused.
test ! -e "$PARASCALE_STAGE_DEPS"
python -m pip install --target "$PARASCALE_STAGE_DEPS" \
  'transformers==4.51.3' sentencepiece
export PYTHONPATH="$PARASCALE_STAGE_DEPS:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
import torch, torch_npu, transformers, yaml, numpy
assert torch.__version__.split('+')[0] == '2.7.1'
assert torch_npu.__version__.split('+')[0] == '2.7.1.post4'
assert transformers.__version__ == '4.51.3'
assert torch.npu.is_available()
print(torch.__version__, torch_npu.__version__, transformers.__version__)
print('Transformers path:', transformers.__file__)
print('Visible NPUs:', torch.npu.device_count())
PY
```

The base environment must also provide the repository's non-model dependencies
(including PyYAML and NumPy). Use the same interpreter and `PYTHONPATH` for
preparation, planning, training and resume. Preserve the isolated target and
record its installed versions for recovery. The command does not install or
repair CANN/driver/torch_npu; stop on a version mismatch. Do not replace the
vendor Torch build with a generic wheel merely to satisfy the version string.

## Select Devices and Config

Set visibility **before** launching any Torch process. These are host/container
logical device IDs; ensure the container actually exposes the chosen devices.
Local torchrun ranks map to the resulting visible NPU list. The YAML explicitly
sets both `runtime.device: npu` and `runtime.accelerator: npu`; HCCL is selected
by the runner, not by an additional ignored YAML backend hint.

```bash
# Two NPUs, DP1 TP2 PP1. For PP2, change both suffixes to pp2.
export ASCEND_RT_VISIBLE_DEVICES=0,1
CONFIG=examples/ascend/example_007_native_parallel_training/acceptance_tp2.yaml
NPROC=2
RESULTS=/data/acceptance/tinyllama-npu-tp2
```

Alternatively, on a node/container exposing eight NPUs:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
CONFIG=examples/ascend/example_007_native_parallel_training/acceptance_3d.yaml
NPROC=8
RESULTS=/data/acceptance/tinyllama-npu-3d
```

| File | DP / TP / PP | Processes | Accumulation | Global batch |
| --- | --- | --- | --- | --- |
| `acceptance_tp2.yaml` | 1 / 2 / 1 | 2 | 4 | 4 |
| `acceptance_pp2.yaml` | 1 / 1 / 2 | 2 | 4 | 4 |
| `acceptance_3d.yaml` | 2 / 2 / 2 | 8 | 2 | 4 |

All are FP32, length 128, microbatch 1, GPipe and rank checkpoints. The exact
topology matrix is enforced; eight ranks is not permission to choose arbitrary
DP8/TP8 layouts. These are bounded recipes pending hardware-specific acceptance,
not a claim of available memory, performance or general single/DP NPU support.

Now execute the shared workflow's asset checks, `prepare-text`, plan/dry-run,
fresh train, resume and evidence checks. Choose new output roots for each fresh
attempt; do not share the same checkpoint root between layouts.

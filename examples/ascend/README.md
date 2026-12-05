# Ascend Examples

Ascend examples use the shared ParaScale runtime with NPU/HCCL hardware hints.
They are examples of configuration and launch style, not separate framework code.

Examples 001-006 provide `run.sh`; distributed examples launch HCCL through
`torchrun` while using the same ParaScale CLI. Example 007 provides explicit
YAML configurations and documented CLI commands for its acceptance workflow.

## Real TinyLlama Stage Training

See [Example 007](example_007_native_parallel_training/README.md) for explicit
NPU/HCCL FP32 TP2, PP2 and eight-rank 3D configurations using the native_parallel
CLI, held-out evaluation and rank-checkpoint resume. The example documents
Torch/torch_npu/Transformers pins and isolated model dependencies; it does not
claim remote hardware acceptance.

## PTQ/QAT and Compression Validation

The [native Ascend INT8 guide](../../docs/quantization.md#native-ascend-int8-execution)
provides a public inference configuration for canonical PTQ/QAT artifacts and
the pinned runtime requirements. NPU kernels stay behind the shared inference
interface; this is not a separate training engine.

For bounded real-model functional validation, inspect
`python tests/benchmarks/scripts/validate_npu_compression.py --help`.
The harness covers PTQ/QAT export and independent-process reload, physical
pruning, and matched CE/KD recovery using explicit local model/token corpora.
Its tuning results do not establish final quality or inference acceleration.
Current W8A16 generation has not passed the speed gate; do not treat lower
model memory as a throughput gain.

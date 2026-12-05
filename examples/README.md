# ParaScale Examples

Examples are organized by hardware target while keeping the framework entrypoint
and runtime architecture unified.

For real TinyLlama 1.1B GPU/NPU training with held-out evaluation and durable
rank-checkpoint resume, see the [native-parallel acceptance recipe](acceptance/tinyllama_native_parallel/README.md).
It includes explicit accelerator selection and separate pinned environments;
asset-free example tests are not hardware qualification.

For requirement-oriented project verification, see [acceptance examples](acceptance/README.md).
The eight-group runner separates functional probes from formal quality/performance
acceptance, preserves missing gates as BLOCKED, and uses the installed training
and inference product commands. Existing hardware examples remain unchanged.

Runtime workload example directories contain:

- `config.json`: a runnable configuration for `python -m parascale.cli`.
- `run.sh`: a thin Linux launcher that resolves the repository root and calls
  the unified ParaScale CLI.
- `README.md`: the command and hardware notes for that example.

From the repository root, run an example with:

```bash
bash examples/<hardware>/<example>/run.sh
```

The scripts resolve the repository root internally, so they can also be invoked
from another working directory by using an absolute script path.

Run outputs, checkpoints, datasets, model weights, and benchmark reports must stay
outside `examples/`.

For local text-to-image generation, see
[016 Diffusion inference](gpu/example_016_diffusion_inference/README.md).
It provides eager and compiled product CLI configurations, not a custom sampler.

## Compression Validation Examples

These examples contain `run.sh` and `README.md`, without a new `config.json`
schema. They reuse the existing validation programs under `tests/benchmarks/`.
Llama uses the Python compression APIs; YOLO validation invokes the standard
ParaScale training runtime. They are real execution paths, not dry runs.

| Example | Explicit inputs | Verification |
| --- | --- | --- |
| [005 Llama PTQ](gpu/example_005_llama_ptq/README.md) | `--tiny` or local pretrained Llama and separate text corpora | Calibration, conversion, export/reload, CE and timing |
| [006 Llama QAT](gpu/example_006_llama_qat/README.md) | `--tiny` or local pretrained Llama and separate text corpora | Genuine updates, observer freeze, conversion and reload |
| [007 Llama distillation](gpu/example_007_llama_distillation/README.md) | `--tiny` or aligned pretrained teacher/student and separate text corpora | Frozen teacher, student updates, CE baseline and export |
| [008 YOLO distillation](gpu/example_008_yolo_distillation/README.md) | Trusted local teacher/student, images/labels, optional evaluation YAML | Official detection loss, feature KD, checkpoint validation and real-data comparison |
| [011 Saved PTQ/QAT inference](gpu/example_011_quantized_artifact_inference/README.md) | Matching local model, canonical INT8 artifact and independent text | Preserved codes/scales, matched BF16 control, actual kernels and throughput/quality gates |

Set `PYTHON` to select the interpreter, `DEVICE` to choose CPU/CUDA, and
`OUTPUT_DIR` to a fresh directory outside `examples/`. Relative paths resolve from
the repository root even when launching elsewhere. Pass `--help` for all options.
Llama defaults to CPU; YOLO defaults to CUDA. These are not Ascend-validated
compression examples. No models or datasets are downloaded implicitly by the
documented local-asset commands.

`--tiny` is always opt-in: random-model smoke is not pretrained-quality evidence.
Examples 005/006 use floating-point reference kernels. Experimental example 011
separately evaluates fused CUDA inference of their saved INT8 artifacts; it uses
`OUTPUT_FILE` and `CUDA_VISIBLE_DEVICES`, not `OUTPUT_DIR`/`DEVICE`.
YOLO COCO128 verifies real-data execution but not unseen-data generalization.
Use the [unified report](../tests/benchmarks/reports/BENCHMARK_REPORT.md) for the
exact executed configurations and limitations.

## Explicit Distributed Parallelism

[009 Distributed parallel training](gpu/example_009_distributed_parallel/README.md)
exercises the experimental Python stage API for DP, TP, PP and four-GPU
two-dimensional combinations. Residual-MLP and Llama decoder fixtures test
numerical parity and checkpoints using synthetic inputs. This does not enable
TP/PP in the ordinary data-parallel backends or certify full eight-GPU 3D parallelism.
See [the API boundary](../docs/distributed_parallel.md).

[010 Complete Llama parallel validation](gpu/example_010_llama_parallel/README.md)
adds local pretrained weights and real text, including embedding, causal loss and
AdamW update checks. SmolLM2 is a DP case; untied TinyLlama admits PP/TP layouts.
These bounded correctness cases do not establish production throughput, model
quality or fresh-process recovery.
The same example also provides a separate real-model TP throughput benchmark
against matched native PyTorch plans, with bounded validation NLL and explicit
measurement exclusions.
It also includes a fresh-process checkpoint comparison with exact per-rank
parameter, Adam-state, RNG and continuation-loss checks on real local Llama/text.

[012 Native parallel training CLI](gpu/example_012_native_parallel_training/README.md)
connects the stage executor to `plan` and `train` with the explicit
`native_parallel` backend. Its YAML examples use local TinyLlama and an immutable
WikiText token corpus, bounded metrics, complete checkpoints and same-topology
resume. It supports the admitted one/two/four-GPU layouts, not arbitrary model
partitioning or eight-rank 3D execution. Follow its README commands instead of
the `run.sh` convention above.

# Real TinyLlama Native Parallel Acceptance

This recipe runs the existing product CLI, not a replacement training loop:
prepare real text, train with initial/final held-out evaluation, save rank
checkpoints, and resume in a new torchrun invocation. Configuration tests do not
qualify hardware execution. Retain actual run evidence for the exact installed
artifact, configuration and hardware before declaring a case accepted. Results
from a different topology or an earlier source snapshot do not qualify that case.

Choose and configure one hardware recipe first:

- [GPU TP2 or PP2](../../gpu/example_012_native_parallel_training/README.md#fp32-cli-acceptance-with-evaluation)
- [Ascend TP2, PP2 or eight-rank 3D](../../ascend/example_007_native_parallel_training/README.md)

Run all commands below from the repository root in the selected environment.
The older eight-group acceptance runner is GPU-oriented and is not the launcher
for this NPU recipe. Do not pass NPU IDs as its `gpu_ids`.

## Real Assets and Shape

Provide the original pretrained
`TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` locally at
`/models/tinyllama`, with its tokenizer, config, original weights, weight indexes
and every referenced shard. No implicit downloads, random miniature fixture,
adapter-only weights, layer truncation or GQA-to-MHA substitution are allowed.
Use trusted immutable assets; retain their revision and hashes with results.

Check the actual local model metadata before allocating accelerator memory:

```bash
python - <<'PY'
import json
from pathlib import Path
c = json.loads(Path('/models/tinyllama/config.json').read_text())
expected = dict(model_type='llama', num_hidden_layers=22, hidden_size=2048,
                intermediate_size=5632, num_attention_heads=32,
                num_key_value_heads=4, vocab_size=32000)
for key, value in expected.items():
    assert c.get(key) == value, (key, c.get(key), value)
assert c.get('tie_word_embeddings', False) is False
assert c.get('attention_dropout', 0.0) == 0.0
assert c.get('pretraining_tp', 1) == 1
print('TinyLlama metadata matches; weight provenance still requires verification')
PY
```

TP2 preserves GQA: each shard owns 16 query heads and 2 KV heads, not replicated
MHA weights. PP2 splits all 22 decoder layers into 11 + 11; the embedding and
output head remain on their respective endpoint stages.

Provide actual WikiText `wikitext-2-raw-v1` train and validation splits as
`/data/wikitext/train.txt` and `/data/wikitext/validation.txt`: UTF-8, one nonempty
document/record per line. Obtain assets separately under their applicable
licenses. Never train on validation/test data. JSON/parquet is not text input.

```bash
python -m parascale.cli prepare-text \
  --input /data/wikitext/train.txt --tokenizer /models/tinyllama \
  --output /data/wikitext-train-tokens
python -m parascale.cli prepare-text \
  --input /data/wikitext/validation.txt --tokenizer /models/tinyllama \
  --output /data/wikitext-validation-tokens
```

Both output directories must be new. Preparation appends EOS per document;
reuse these immutable artifacts across hardware cases. Use the same fast local
tokenizer. The bounded recipe needs at least 2,048 prepared training tokens for
the complete train + resume pair and 1,024 validation tokens. Each block is 128
tokens, scoring 127 next-token predictions. Validation rejects identical source
or payload hashes, but does not detect semantic overlap or pretraining leakage.

## Configuration Contract

All five YAML files select FP32, SDPA, AdamW, `ddp_comm_hook: none`,
`checkpoint_format: rank`, no scheduler, microbatch 1 and global batch 4.
TP2/PP2 use accumulation 4; DP2 TP2 PP2 uses accumulation 2. GPipe is explicit.
Shuffle/repeat are disabled to expose cursor continuation and corpus exhaustion.
Each invocation performs **two additional optimizer updates**, not a target
absolute step. Initial training ends at 2; resuming it ends at 4.

`evaluation.max_batches: 2` means two complete executor windows, not two
microbatches. Every invocation evaluates the same held-out prefix before and
after training: 8 blocks, 1,024 input tokens, 1,016 scored tokens per evaluation.
DP partitions those blocks; TP/PP replication does not multiply sample counts.
This is bounded disjoint-block NLL/perplexity, not full-corpus sliding-window PPL.

Edit the selected YAML's literal model, corpus, checkpoint and run paths to
match the machine. Do not assume shell variables inside YAML expand. Every rank
must see the same assets and durable shared checkpoint filesystem. Use separate
checkpoint/run/result roots per accelerator, topology and fresh attempt. The
provided output paths are already distinct across the five cases.

## Plan, Train and Resume

The hardware README sets `CONFIG`, `NPROC`, visible devices and `RESULTS`.
The result directory must be new and outside the checkout; its parent may exist.
The configured checkpoint root must contain no prior snapshots for a fresh run.

```bash
set -euo pipefail
export CONFIG NPROC RESULTS
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$(dirname "$RESULTS")"
mkdir "$RESULTS"
python -m pip freeze > "$RESULTS/environment.txt"
cp "$CONFIG" "$RESULTS/config.yaml"
git rev-parse HEAD > "$RESULTS/source-commit.txt"
git diff > "$RESULTS/source-working-tree.patch"
python - <<'PY'
import hashlib, json, os
from pathlib import Path
paths = sorted({*Path('parascale').rglob('*.py'),
                *Path('examples').rglob('*.py'), Path('pyproject.toml')})
hashes = {}
for path in paths:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    hashes[path.as_posix()] = digest.hexdigest()
(Path(os.environ['RESULTS']) / 'source-sha256.json').write_text(
    json.dumps(hashes, indent=2) + '\n')
PY
python -m parascale.cli plan --config "$CONFIG" --json > "$RESULTS/plan.json"
python -m parascale.cli train --config "$CONFIG" --dry-run > "$RESULTS/dry-run.json"

python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port=29500 \
  -m parascale.cli train --config "$CONFIG" \
  --output "$RESULTS/train.json" 2>&1 | tee "$RESULTS/train.log"

python -m torch.distributed.run --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port=29500 \
  -m parascale.cli train --config "$CONFIG" --resume-latest \
  --output "$RESULTS/resume.json" 2>&1 | tee "$RESULTS/resume.log"
```

Use an unused rendezvous port. One process owns one visible device; world size
must equal DP * TP * PP on one node. Always use the selected environment's
`python -m torch.distributed.run`. Planning never proves asset availability,
free memory, backend admission or performance. Evaluation is part of `train`;
there is no separate native-stage evaluation command to invoke here.

Use a clean committed checkout or retain a source-file hash manifest covering
the executed source, including untracked files. `git diff` alone omits untracked
files and staged changes. The command above hashes every Python file under
`parascale/` and `examples/`, tracked or not, plus package metadata; the selected
configuration is copied separately. Preserve the matching source files too:
hashes identify bytes but cannot reconstruct missing source. Freeze this source
for train, control and resume; record any external overlays with equivalent hashes.

As an alternative to `--resume-latest`, use `--resume-step 2` on the second
invocation, never both flags. Do not run both alternatives sequentially against
the same root: that would collide with the existing step-4 snapshot.

## Inspect Acceptance Evidence

After both real invocations succeed, run this metadata/integrity check:

```bash
python - <<'PY'
import json, math, os
from pathlib import Path
from examples.acceptance.checks import check_training
from parascale.commands.common import load_config_file
from parascale.runtime.stage_plan import build_stage_training_plan
from parascale.parallel.checkpoint_catalog import inspect_stage_checkpoint
root = Path(os.environ['RESULTS'])
plan = build_stage_training_plan(load_config_file(root / 'config.yaml'))
layout = (plan.topology.dp_size, plan.topology.tp_size, plan.topology.pp_size)
train, resume = [json.loads((root / name).read_text())
                 for name in ('train.json', 'resume.json')]
print(check_training(train, resume, 2, layout=layout))
identities = []
for result, initial in ((train, 0), (resume, 2)):
    assert result['plan']['accelerator'] == plan.accelerator
    assert result['precision'] == 'fp32'
    assert result['checkpoint']['format'] == 'rank'
    assert result['samples'] == 8 and result['scored_tokens'] == 1016
    inspect_stage_checkpoint(Path(result['checkpoint']['path']))
    for when, step in (('initial', initial), ('final', initial + 2)):
        metric = result['evaluation'][when]
        assert metric['global_step'] == step
        assert metric['scored_tokens'] == 1016
        assert metric['block_count'] == 8
        assert math.isfinite(metric['nll']) and math.isfinite(metric['perplexity'])
        identities.append(metric['corpus_identity'])
assert all(identity == identities[0] for identity in identities)
print('Functional train/evaluation/rank-resume checks passed; not a quality or speed verdict')
PY
```

Preserve both complete `step-00000002` and `step-00000004` directories, logs,
JSON summaries, the copied config, source state, dependency versions, model/data
identities, device model and driver/CANN or CUDA/NCCL versions. Record the NPU
container image digest, not only a mutable tag. Checkpoints contain trusted
serialized training state; do not load untrusted or concurrently modified files.

## Limits and Failure Handling

- This is functional short-run acceptance, not loss-decrease, native-reference
  parity, numerical convergence, speedup, memory-capacity or long-soak evidence.
  Compare resume initial NLL with train final NLL separately under a declared
  tolerance; the checks above do not establish bitwise continuation.
- FP32 model, gradients and AdamW state are substantial even at length 128.
  Every rank initially loads the full model on CPU; budget host RAM, device RAM
  and disk for two retained snapshots plus the next pending snapshot. Rank
  checkpoints duplicate DDP-replicated state across DP ranks; this does not
  describe FSDP2-sharded DP state in DP+TP compositions. No memory guarantee is made.
- The NPU boundary is explicit FP32, HCCL and rank checkpoints. No NPU BF16,
  FP16, DCP or BF16 compression. Do not install the CUDA `parallel` extra into
  the Ascend environment. `runtime.device: auto` still means CUDA.
- CUDA CLI remains bounded to four ranks; the eight-rank file is NPU-only.
  NPU single-device/pure-DP admission is separately qualified; none is implied
  by these TP/PP recipes. No CPU execution or multi-node recipe is supplied.
- No activation checkpointing, QAT, four-bit optimizer or ZeRO. This is not a
  generic FSDP/DeepSpeed backend recipe: native DP+TP composition uses FSDP2
  sharding internally, including the DP2 TP2 PP2 configuration.
  Do not change topology, precision, data, optimizer, source or dependency
  versions between train and resume. NPU identity includes torch_npu version;
  checkpoints are not interchangeable across CUDA and NPU or Torch versions.
- A failed run may leave newer or incomplete snapshot directories. Preserve and
  explicitly relocate conflicts outside the checkpoint root before retrying;
  latest discovery does not authorize overwriting them. Do not delete evidence,
  rename step numbers, edit manifests or silently start a different model.

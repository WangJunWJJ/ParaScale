# -*- coding: utf-8 -*-
# @Time : 2026/6/10 下午3:15
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""ParaScale v1 public API.

ParaScale now exposes the runtime-first architecture directly. Historical
Engine/ParaEngine and eager parallel wrappers were removed before public
release, so new development should use config, planning, runtime, checkpoint,
data, and serving contracts.
"""

from importlib import import_module as _import_module

_EXPORTS = {
    "__version__": "._version",
    "PUBLIC_API_VERSION": "._version",
    "CURRENT_CONFIG_SCHEMA_VERSION": ".configuration",
    "migrate_config_schema": ".configuration",
    "validate_config_schema": ".configuration",
    "ParaScaleConfig": ".config",
    "LayeredParaScaleConfig": ".config",
    "WorkloadConfig": ".config",
    "ParallelConfig": ".config",
    "BackendConfig": ".config",
    "DataPipelineConfig": ".config",
    "TrainingRunConfig": ".config",
    "QuantizationConfig": ".config",
    "RuntimePlan": ".contracts",
    "DevicePlan": ".contracts",
    "BackendPlan": ".contracts",
    "CommunicationPlan": ".contracts",
    "DataPlan": ".contracts",
    "CheckpointPlan": ".contracts",
    "InferencePlan": ".contracts",
    "BatchEstimate": ".data",
    "DataLoaderPlan": ".data",
    "LengthBucketSampler": ".data",
    "TokenBudgetBatchSampler": ".data",
    "DistributedTokenBudgetBatchSampler": ".data",
    "MultiModalBatchSchema": ".data",
    "MultiModalCollator": ".data",
    "MultiModalDataPipeline": ".data",
    "PatchTokenBatchSampler": ".data",
    "ResolutionBucketSampler": ".data",
    "VisionCollator": ".data",
    "ImageFolderProfile": ".data",
    "VisionMetadataCache": ".data",
    "VisionThroughputProfile": ".data",
    "VisionThroughputProfiler": ".data",
    "build_dataloader_plan": ".data",
    "estimate_patch_tokens": ".data",
    "estimate_sample_tokens": ".data",
    "profile_image_folder": ".data",
    "normalize_multimodal_sample": ".data",
    "MultiModalTaskSpec": ".data.multimodal",
    "VlmLoraSpec": ".data.multimodal",
    "ContrastivePairSpec": ".data.multimodal",
    "TokenCostEstimate": ".data.multimodal",
    "estimate_multimodal_token_cost": ".data.multimodal",
    "DeviceBackend": ".core",
    "CpuDeviceBackend": ".core",
    "NvidiaDeviceBackend": ".core",
    "AscendDeviceBackend": ".core",
    "CollectiveBackend": ".core",
    "MockCollectiveBackend": ".core",
    "TorchDistributedCollectiveBackend": ".core",
    "DeviceSpec": ".core",
    "NodeSpec": ".core",
    "ClusterTopology": ".core",
    "StrategyPlan": ".strategy",
    "BatchRuntimeStats": ".strategy",
    "RuntimeProfile": ".strategy",
    "StrategyTuningResult": ".strategy",
    "NodeGroup": ".strategy",
    "HeterogeneousParallelPlan": ".strategy",
    "build_runtime_profile": ".strategy",
    "build_strategy_plan": ".strategy",
    "build_heterogeneous_parallel_plan": ".strategy",
    "build_oom_retry_plan": ".strategy",
    "apply_strategy_tuning": ".strategy",
    "tune_strategy_from_runtime": ".strategy",
    "RuntimeContext": ".runtime",
    "WorkloadDescriptor": ".runtime",
    "LaunchPlan": ".runtime",
    "BenchmarkPlan": ".runtime",
    "BenchmarkScenario": ".runtime",
    "build_benchmark_plan": ".runtime",
    "build_launch_plan": ".runtime",
    "build_runtime_context": ".runtime",
    "TrainEngine": ".runtime",
    "TrainState": ".runtime",
    "InferenceEngine": ".runtime",
    "InferenceState": ".runtime",
    "TrainingBackend": ".runtime",
    "AscendNativeTrainingBackend": ".runtime",
    "NativeTrainingBackend": ".runtime",
    "FSDPTrainingBackend": ".runtime",
    "DeepSpeedTrainingBackend": ".runtime",
    "TrainingBackendRegistry": ".runtime",
    "create_runtime_training_backend": ".runtime",
    "default_training_backend_registry": ".runtime",
    "CheckpointManifest": ".checkpoint",
    "CheckpointManager": ".checkpoint",
    "CheckpointValidationReport": ".checkpoint",
    "CheckpointValidator": ".checkpoint",
    "CheckpointConversionPlan": ".checkpoint",
    "CheckpointConverter": ".checkpoint",
    "ServingEngine": ".serving",
    "ContinuousBatchScheduler": ".serving",
    "KVCacheManager": ".serving",
    "SamplingConfig": ".serving",
    "ServeRequest": ".serving",
    "ServeResponse": ".serving",
    "ParallelDimension": ".parallel",
    "ParallelPlan": ".parallel",
    "build_parallel_plan": ".parallel",
    "SequenceParallelAdapter": ".parallel",
    "SequenceParallelConfig": ".parallel",
    "SequenceShardSpec": ".parallel",
    "CompressionStats": ".parallel",
    "GradientCompressor": ".parallel",
    "IdentityCompressor": ".parallel",
    "TopKCompressor": ".parallel",
    "OneBitCompressor": ".parallel",
    "build_gradient_compressor": ".parallel",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(_import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

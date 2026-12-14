"""Intelligent local LLM recommendation engine based on detected hardware."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from llm.hardware_detector import HardwareProfile


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    parameter_count: str
    params_billions: float
    default_context_length: int
    download_size_fp16_gb: float
    supports_4bit: bool = True
    is_gemma4_multimodal: bool = False


# Curated Hugging Face models compatible with RepoMIND's transformers backend.
MODEL_CATALOG: list[ModelSpec] = [
    ModelSpec(
        model_name="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        parameter_count="0.5B",
        params_billions=0.5,
        default_context_length=4096,
        download_size_fp16_gb=1.0,
        supports_4bit=True,
    ),
    ModelSpec(
        model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        parameter_count="1.5B",
        params_billions=1.5,
        default_context_length=4096,
        download_size_fp16_gb=3.1,
        supports_4bit=True,
    ),
    ModelSpec(
        model_name="google/gemma-4-E2B-it",
        parameter_count="2.3B",
        params_billions=2.3,
        default_context_length=4096,
        download_size_fp16_gb=5.0,
        supports_4bit=True,
        is_gemma4_multimodal=True,
    ),
    ModelSpec(
        model_name="Qwen/Qwen2.5-Coder-3B-Instruct",
        parameter_count="3.1B",
        params_billions=3.1,
        default_context_length=4096,
        download_size_fp16_gb=6.2,
        supports_4bit=True,
    ),
    ModelSpec(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
        parameter_count="7.6B",
        params_billions=7.6,
        default_context_length=4096,
        download_size_fp16_gb=15.2,
        supports_4bit=True,
    ),
]


@dataclass
class ModelRecommendation:
    tier_label: str  # "Best Performance", "Balanced", "Lightweight"
    model_name: str
    parameter_count: str
    quantization: str
    download_size_gb: float
    estimated_ram_gb: float
    estimated_vram_gb: float
    context_length: int
    compatibility: str
    inference_backend: str
    device: str
    is_gemma4_multimodal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_memory_requirements(
    spec: ModelSpec,
    *,
    use_4bit: bool,
    use_gpu: bool,
    context_length: int,
) -> tuple[float, float]:
    """Estimate (ram_gb, vram_gb) including weights, KV cache, and runtime overhead.

    These are engineering estimates, not guaranteed runtime values.
    """
    weight_gb = spec.params_billions * (0.65 if use_4bit else 2.0)
    kv_cache_gb = (context_length / 4096.0) * (0.35 * spec.params_billions + 0.25)
    runtime_overhead_gb = 0.9 if use_gpu else 1.2

    if use_gpu:
        vram_gb = round(weight_gb + kv_cache_gb + 0.6, 2)
        ram_gb = round(runtime_overhead_gb + 0.6, 2)
    else:
        vram_gb = 0.0
        ram_gb = round(weight_gb + kv_cache_gb + runtime_overhead_gb, 2)
    return ram_gb, vram_gb


def recommend_models(
    profile: HardwareProfile,
    context_length: int = 4096,
) -> list[ModelRecommendation]:
    """Recommend up to 3 compatible local models (Best, Balanced, Lightweight)."""
    use_gpu = profile.recommended_device == "cuda" and profile.cuda_inference_verified
    can_4bit = use_gpu and profile.bitsandbytes_available

    compatible: list[tuple[float, ModelRecommendation]] = []

    for spec in MODEL_CATALOG:
        ctx = min(context_length, spec.default_context_length)
        # Prefer 4-bit on GPU when bitsandbytes is available; CPU runs FP16/FP32 via transformers.
        use_4bit = can_4bit and spec.supports_4bit
        quant_label = "4-bit NF4 (bitsandbytes)" if use_4bit else "FP16/FP32"
        backend = "transformers+bitsandbytes" if use_4bit else "transformers"
        device = "cuda" if use_gpu else "cpu"

        est_ram, est_vram = estimate_memory_requirements(
            spec,
            use_4bit=use_4bit,
            use_gpu=use_gpu,
            context_length=ctx,
        )

        # Require headroom so the OS and embedding/reranker models can coexist.
        ram_ok = est_ram <= profile.available_ram_gb * 0.85
        vram_ok = (not use_gpu) or (est_vram <= profile.gpu_vram_gb * 0.92)
        disk_ok = spec.download_size_fp16_gb <= max(profile.disk_free_gb - 1.0, 0.0)

        if not (ram_ok and vram_ok and disk_ok):
            continue

        if use_gpu:
            compat_note = (
                f"Estimated to fit {profile.gpu_vram_gb:.1f} GB VRAM on {profile.gpu_model} "
                f"(approximate; depends on active apps)."
            )
        else:
            compat_note = (
                f"CPU-compatible within {profile.available_ram_gb:.1f} GB available RAM "
                f"(approximate; slower than GPU)."
            )

        rec = ModelRecommendation(
            tier_label="",
            model_name=spec.model_name,
            parameter_count=spec.parameter_count,
            quantization=quant_label,
            download_size_gb=spec.download_size_fp16_gb,
            estimated_ram_gb=est_ram,
            estimated_vram_gb=est_vram,
            context_length=ctx,
            compatibility=compat_note,
            inference_backend=backend,
            device=device,
            is_gemma4_multimodal=spec.is_gemma4_multimodal,
        )
        compatible.append((spec.params_billions, rec))

    if not compatible:
        return []

    # Sort largest -> smallest
    compatible.sort(key=lambda item: item[0], reverse=True)
    ordered = [item[1] for item in compatible]

    if len(ordered) == 1:
        ordered[0].tier_label = "Lightweight"
        return [ordered[0]]

    if len(ordered) == 2:
        ordered[0].tier_label = "Best Performance"
        ordered[1].tier_label = "Lightweight"
        return ordered

    best = ordered[0]
    best.tier_label = "Best Performance"
    mid = ordered[len(ordered) // 2]
    mid.tier_label = "Balanced"
    light = ordered[-1]
    light.tier_label = "Lightweight"
    return [best, mid, light]


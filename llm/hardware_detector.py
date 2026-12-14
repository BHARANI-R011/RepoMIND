"""Automatic hardware detection and inference compatibility assessment."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil


@dataclass
class HardwareProfile:
    """Snapshot of system CPU, RAM, GPU, disk, and inference compatibility."""

    os_name: str
    os_version: str
    architecture: str
    cpu_model: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    total_ram_gb: float
    available_ram_gb: float
    disk_free_gb: float
    gpu_model: str | None
    gpu_vram_gb: float
    cuda_available: bool
    cuda_version: str | None
    cuda_inference_verified: bool
    rocm_available: bool
    mps_available: bool
    bitsandbytes_available: bool
    tier: str  # "low-end", "mid-range", or "high-end"
    recommended_device: str  # "cuda", "mps", or "cpu"
    assessment_notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_cpu_model() -> str:
    proc = platform.processor().strip()
    if proc:
        return proc
    return platform.machine() or "Unknown CPU"


def _verify_cuda_inference(torch_module: Any) -> tuple[bool, str | None]:
    """Verify actual tensor allocation and compute on CUDA rather than trusting driver presence."""
    try:
        a = torch_module.zeros((8, 8), device="cuda:0", dtype=torch_module.float16)
        b = a @ a
        _ = float(b.sum().item())
        torch_module.cuda.synchronize(0)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _check_bitsandbytes() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:
        return False


def classify_hardware(
    *,
    total_ram_gb: float,
    available_ram_gb: float,
    gpu_vram_gb: float,
    cuda_inference_verified: bool,
    mps_available: bool = False,
) -> tuple[str, str, list[str]]:
    """Classify hardware into low-end / mid-range / high-end and pick recommended device."""
    notes: list[str] = []

    if cuda_inference_verified and gpu_vram_gb >= 8.0 and total_ram_gb >= 16.0:
        tier = "high-end"
        device = "cuda"
        notes.append(
            f"Dedicated NVIDIA GPU verified ({gpu_vram_gb:.1f} GB VRAM) with {total_ram_gb:.1f} GB RAM."
        )
    elif cuda_inference_verified and gpu_vram_gb >= 3.5 and total_ram_gb >= 12.0:
        tier = "mid-range"
        device = "cuda"
        notes.append(
            f"NVIDIA GPU verified ({gpu_vram_gb:.1f} GB VRAM); 4-bit quantization recommended to fit VRAM."
        )
        if available_ram_gb < 4.0:
            notes.append(
                f"Currently only {available_ram_gb:.2f} GB RAM is free; close heavy background apps before loading large models."
            )
    elif mps_available and total_ram_gb >= 16.0:
        tier = "mid-range"
        device = "mps"
        notes.append("Apple Metal (MPS) acceleration available.")
    elif total_ram_gb >= 16.0 and available_ram_gb >= 8.0 and not cuda_inference_verified:
        tier = "mid-range" if gpu_vram_gb == 0 else "low-end"
        device = "cpu"
        notes.append("No verified GPU acceleration; CPU inference recommended with lightweight/quantized models.")
    else:
        tier = "low-end"
        device = "cpu"
        notes.append("Limited RAM/VRAM or CPU-only environment; lightweight model recommended.")

    return tier, device, notes


def detect_hardware(models_dir: str | Path = "models") -> HardwareProfile:
    """Collect OS, CPU, RAM, disk, GPU, and actual inference compatibility."""
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024 ** 3), 2)
    available_ram_gb = round(vm.available / (1024 ** 3), 2)

    disk_target = Path(models_dir)
    check_path = disk_target if disk_target.exists() else Path(os.getcwd())
    disk_free_gb = round(shutil.disk_usage(check_path).free / (1024 ** 3), 2)

    cpu_phys = psutil.cpu_count(logical=False) or 1
    cpu_log = psutil.cpu_count(logical=True) or cpu_phys

    gpu_model: str | None = None
    gpu_vram_gb = 0.0
    cuda_available = False
    cuda_version: str | None = None
    cuda_verified = False
    rocm_available = False
    mps_available = False
    extra_notes: list[str] = []

    try:
        import torch

        cuda_version = getattr(torch.version, "cuda", None)
        rocm_available = bool(getattr(torch.version, "hip", None))
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_available = bool(mps_backend and mps_backend.is_available())

        if torch.cuda.is_available():
            cuda_available = True
            try:
                gpu_model = torch.cuda.get_device_name(0)
                gpu_vram_gb = round(
                    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3),
                    2,
                )
            except Exception as exc:
                extra_notes.append(f"GPU properties unavailable: {exc}")

            cuda_verified, err = _verify_cuda_inference(torch)
            if not cuda_verified:
                extra_notes.append(
                    f"CUDA reported available but inference verification failed ({err}); falling back to CPU."
                )
    except Exception as exc:
        extra_notes.append(f"PyTorch hardware probe warning: {exc}")

    bnb_available = _check_bitsandbytes()
    tier, rec_device, tier_notes = classify_hardware(
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        gpu_vram_gb=gpu_vram_gb,
        cuda_inference_verified=cuda_verified,
        mps_available=mps_available,
    )

    return HardwareProfile(
        os_name=platform.system(),
        os_version=platform.release(),
        architecture=platform.machine(),
        cpu_model=_detect_cpu_model(),
        cpu_cores_physical=cpu_phys,
        cpu_cores_logical=cpu_log,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        disk_free_gb=disk_free_gb,
        gpu_model=gpu_model,
        gpu_vram_gb=gpu_vram_gb,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        cuda_inference_verified=cuda_verified,
        rocm_available=rocm_available,
        mps_available=mps_available,
        bitsandbytes_available=bnb_available,
        tier=tier,
        recommended_device=rec_device,
        assessment_notes=[*tier_notes, *extra_notes],
    )


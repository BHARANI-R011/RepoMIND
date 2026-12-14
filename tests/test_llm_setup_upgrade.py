"""Automated tests for interactive LLM setup, hardware detection, and provider switching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from llm.cloud_provider import CloudLLMProvider, validate_cloud_credentials
from llm.config_manager import ConfigManager, LLMConfig
from llm.hardware_detector import HardwareProfile, classify_hardware, detect_hardware
from llm.llm_manager import LLMManager
from llm.local_provider import LocalTransformersProvider
from llm.model_downloader import download_model, verify_local_model
from llm.model_recommender import recommend_models


def _make_profile(
    *,
    total_ram_gb: float = 16.0,
    available_ram_gb: float = 12.0,
    disk_free_gb: float = 50.0,
    gpu_model: str | None = "NVIDIA GeForce RTX 4060",
    gpu_vram_gb: float = 8.0,
    cuda_verified: bool = True,
    bnb: bool = True,
    tier: str = "high-end",
    device: str = "cuda",
) -> HardwareProfile:
    return HardwareProfile(
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        cpu_model="Test CPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        disk_free_gb=disk_free_gb,
        gpu_model=gpu_model,
        gpu_vram_gb=gpu_vram_gb,
        cuda_available=cuda_verified,
        cuda_version="12.4" if cuda_verified else None,
        cuda_inference_verified=cuda_verified,
        rocm_available=False,
        mps_available=False,
        bitsandbytes_available=bnb,
        tier=tier,
        recommended_device=device,
        assessment_notes=["Test profile"],
    )


def test_hardware_detection_and_classification():
    profile = detect_hardware()
    assert profile.total_ram_gb > 0
    assert profile.available_ram_gb > 0
    assert profile.cpu_cores_logical >= 1
    assert profile.tier in {"low-end", "mid-range", "high-end"}

    tier_hi, dev_hi, _ = classify_hardware(
        total_ram_gb=32.0, available_ram_gb=24.0, gpu_vram_gb=12.0, cuda_inference_verified=True
    )
    assert (tier_hi, dev_hi) == ("high-end", "cuda")

    tier_mid, dev_mid, _ = classify_hardware(
        total_ram_gb=16.0, available_ram_gb=10.0, gpu_vram_gb=4.0, cuda_inference_verified=True
    )
    assert (tier_mid, dev_mid) == ("mid-range", "cuda")

    # Broken CUDA driver must fall back to CPU, never falsely claim CUDA
    tier_low, dev_low, _ = classify_hardware(
        total_ram_gb=8.0, available_ram_gb=4.0, gpu_vram_gb=8.0, cuda_inference_verified=False
    )
    assert (tier_low, dev_low) == ("low-end", "cpu")


def test_model_recommender_tiers_and_insufficient_hardware():
    high_end = _make_profile(total_ram_gb=32.0, available_ram_gb=24.0, gpu_vram_gb=12.0)
    recs = recommend_models(high_end)
    assert len(recs) == 3
    assert [r.tier_label for r in recs] == ["Best Performance", "Balanced", "Lightweight"]
    assert all(r.inference_backend == "transformers+bitsandbytes" for r in recs)

    tiny = _make_profile(
        total_ram_gb=2.0,
        available_ram_gb=0.5,
        disk_free_gb=0.2,
        gpu_model=None,
        gpu_vram_gb=0.0,
        cuda_verified=False,
        tier="low-end",
        device="cpu",
    )
    assert recommend_models(tiny) == []


def test_config_persistence_never_stores_plaintext_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    cfg_mgr = ConfigManager(
        config_path=tmp_path / ".coderag" / "config.json",
        env_path=tmp_path / ".env",
    )
    # Force .env fallback by blocking keyring if present
    import sys
    monkeypatch.setitem(sys.modules, "keyring", None)

    ref = cfg_mgr.store_api_key("groq", "gsk_secret_value_12345")
    assert ref == "env:LLM_API_KEY"

    cfg = LLMConfig(
        provider_type="cloud",
        cloud_provider="groq",
        cloud_base_url="https://api.groq.com/openai/v1",
        cloud_model="llama-3.3-70b-versatile",
        credential_ref=ref,
    )
    cfg_mgr.save(cfg)

    raw_json = (tmp_path / ".coderag" / "config.json").read_text(encoding="utf-8")
    assert "gsk_secret_value_12345" not in raw_json

    loaded = cfg_mgr.load()
    assert loaded is not None
    assert loaded.provider_type == "cloud"
    assert cfg_mgr.resolve_api_key(loaded) == "gsk_secret_value_12345"


def test_cloud_api_key_validation_mocked_responses():
    def make_client(status_code: int | None = None, exc: Exception | None = None):
        class _Client:
            def __init__(self, timeout=15.0):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def post(self, url, headers=None, json=None):
                if exc is not None:
                    raise exc
                return SimpleNamespace(status_code=status_code)

        return _Client

    ok, _ = validate_cloud_credentials(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_valid",
        model="llama-3.3-70b-versatile",
        client_factory=make_client(200),
    )
    assert ok is True

    ok_401, msg_401 = validate_cloud_credentials(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_bad",
        model="llama-3.3-70b-versatile",
        client_factory=make_client(401),
    )
    assert ok_401 is False
    assert "401" in msg_401

    ok_429, msg_429 = validate_cloud_credentials(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_rate",
        model="llama-3.3-70b-versatile",
        client_factory=make_client(429),
    )
    assert ok_429 is False
    assert "429" in msg_429

    ok_net, msg_net = validate_cloud_credentials(
        base_url="https://api.groq.com/openai/v1",
        api_key="gsk_net",
        model="llama-3.3-70b-versatile",
        client_factory=make_client(exc=httpx.ConnectError("offline")),
    )
    assert ok_net is False
    assert "Network error" in msg_net


def test_local_model_verification_and_download_handling(tmp_path: Path):
    models_root = tmp_path / "models"
    model_dir = models_root / "Qwen--Qwen2.5-Coder-0.5B-Instruct"

    valid, _ = verify_local_model(model_dir)
    assert valid is False

    # Insufficient disk space
    ok_disk, msg_disk, _ = download_model(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        estimated_size_gb=999999.0,
        models_root=models_root,
    )
    assert ok_disk is False
    assert "Insufficient disk space" in msg_disk

    # Network failure during download
    def failing_dl(repo_id, local_dir):
        raise RuntimeError("Connection reset")

    ok_fail, msg_fail, _ = download_model(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        estimated_size_gb=0.1,
        models_root=models_root,
        downloader_fn=failing_dl,
    )
    assert ok_fail is False
    assert "download failed" in msg_fail.lower()

    # Successful download + verification + duplicate-skip
    calls = {"count": 0}

    def ok_dl(repo_id, local_dir):
        calls["count"] += 1
        p = Path(local_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
        (p / "model.safetensors").write_bytes(b"weights")

    ok1, _, path1 = download_model(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        estimated_size_gb=0.1,
        models_root=models_root,
        downloader_fn=ok_dl,
    )
    assert ok1 is True
    assert path1 == model_dir
    assert calls["count"] == 1

    # Calling again with overwrite=False reuses verified model without re-downloading
    ok2, msg2, _ = download_model(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        estimated_size_gb=0.1,
        models_root=models_root,
        overwrite=False,
        downloader_fn=ok_dl,
    )
    assert ok2 is True
    assert "existing verified model" in msg2.lower()
    assert calls["count"] == 1


def test_startup_wizard_cloud_local_and_provider_switching(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import sys
    monkeypatch.setitem(sys.modules, "keyring", None)

    cfg_mgr = ConfigManager(
        config_path=tmp_path / ".coderag" / "config.json",
        env_path=tmp_path / ".env",
    )

    class _FakeLocalProvider(LocalTransformersProvider):
        def is_available(self):
            return verify_local_model(self.model_path)

        def test_generation(self):
            return True, "READY"

    def _fake_downloader(model_name, *, estimated_size_gb=1.0, overwrite=False):
        target = tmp_path / "models" / model_name.replace("/", "--")
        target.mkdir(parents=True, exist_ok=True)
        (target / "config.json").write_text("{}", encoding="utf-8")
        (target / "model.safetensors").write_bytes(b"123")
        return True, f"Downloaded {model_name}", target

    manager = LLMManager(
        config_manager=cfg_mgr,
        hardware_detector=lambda: _make_profile(),
        credential_validator=lambda **kwargs: (True, "OK"),
        model_downloader=_fake_downloader,
        local_provider_cls=_FakeLocalProvider,
    )

    # 1. First launch: Cloud setup
    cloud_inputs = iter(["1", "1", "llama-3.3-70b-versatile"])
    cfg_cloud, prov_cloud = manager.ensure_configured(
        interactive=True,
        input_fn=lambda _: next(cloud_inputs),
        secret_fn=lambda _: "gsk_test_cloud_key",
        print_fn=lambda _: None,
    )
    assert cfg_cloud.provider_type == "cloud"
    assert isinstance(prov_cloud, CloudLLMProvider)

    # 2. Subsequent launch skips wizard when config is valid
    cfg_reloaded, prov_reloaded = manager.ensure_configured(
        interactive=True,
        input_fn=lambda _: pytest.fail("Wizard should not run when saved config is valid"),
        print_fn=lambda _: None,
    )
    assert cfg_reloaded.provider_type == "cloud"
    assert isinstance(prov_reloaded, CloudLLMProvider)

    # 3. Switch to Local mode via wizard
    local_inputs = iter(["2", "1", "y"])
    cfg_local = manager.run_setup_wizard(
        input_fn=lambda _: next(local_inputs),
        print_fn=lambda _: None,
    )
    assert cfg_local.provider_type == "local"
    prov_local = manager.build_provider(cfg_local)
    assert isinstance(prov_local, _FakeLocalProvider)

    # 4. Missing local model triggers recovery error in non-interactive mode (no silent Cloud fallback!)
    (Path(cfg_local.local_model_path) / "model.safetensors").unlink()
    with pytest.raises(RuntimeError, match="Invalid saved LLM configuration"):
        manager.ensure_configured(interactive=False, print_fn=lambda _: None)


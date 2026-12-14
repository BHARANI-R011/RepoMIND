"""Startup LLM setup wizard, provider factory, and mode-switching manager."""

from __future__ import annotations

import getpass
from typing import Any, Callable

from llm.cloud_provider import (
    CLOUD_PROVIDERS,
    CloudLLMProvider,
    validate_cloud_credentials,
)
from llm.config_manager import ConfigManager, LLMConfig
from llm.hardware_detector import HardwareProfile, detect_hardware
from llm.llm_provider import LLMProvider
from llm.local_provider import LocalTransformersProvider
from llm.model_downloader import download_model, model_dir_for, verify_local_model
from llm.model_recommender import ModelRecommendation, recommend_models


class LLMManager:
    """Coordinates Cloud vs. Local LLM setup, validation, and provider creation."""

    def __init__(
        self,
        config_manager: ConfigManager | None = None,
        hardware_detector: Callable[[], HardwareProfile] = detect_hardware,
        recommender: Callable[[HardwareProfile], list[ModelRecommendation]] = recommend_models,
        credential_validator: Callable[..., tuple[bool, str]] = validate_cloud_credentials,
        model_downloader: Callable[..., tuple[bool, str, Any]] = download_model,
        local_provider_cls: type[LocalTransformersProvider] = LocalTransformersProvider,
    ):
        self.config_manager = config_manager or ConfigManager()
        self.hardware_detector = hardware_detector
        self.recommender = recommender
        self.credential_validator = credential_validator
        self.model_downloader = model_downloader
        self.local_provider_cls = local_provider_cls

    def build_provider(self, config: LLMConfig) -> LLMProvider:
        """Instantiate the configured Cloud or Local provider without silent fallback."""
        if config.provider_type == "cloud":
            api_key = self.config_manager.resolve_api_key(config)
            return CloudLLMProvider(
                provider_id=config.cloud_provider,
                api_key=api_key,
                base_url=config.cloud_base_url,
                model=config.cloud_model,
            )

        if config.provider_type == "local":
            return self.local_provider_cls(
                model_name=config.local_model_name,
                model_path=config.local_model_path,
                device_preference=config.device_preference,
                quantization=config.quantization,
                context_length=config.context_length,
            )

        raise ValueError(f"Unsupported provider_type: {config.provider_type!r}")

    def validate_saved_config(self, config: LLMConfig) -> tuple[bool, str]:
        """Check that saved credentials or local model files are still valid."""
        if config.provider_type == "cloud":
            api_key = self.config_manager.resolve_api_key(config)
            if not api_key:
                return False, "Saved cloud configuration is missing an API key."
            return True, f"Cloud mode configured ({config.cloud_provider}: {config.cloud_model})."

        if config.provider_type == "local":
            if not config.local_model_path:
                return False, "Saved local configuration has no model path."
            valid, msg = verify_local_model(config.local_model_path)
            if not valid:
                return False, msg
            return True, f"Local mode configured ({config.local_model_name} at {config.local_model_path})."

        return False, f"Unknown provider_type: {config.provider_type}"

    @staticmethod
    def _format_hardware_summary(profile: HardwareProfile) -> str:
        gpu_line = (
            f"{profile.gpu_model} ({profile.gpu_vram_gb:.2f} GB VRAM, "
            f"CUDA {profile.cuda_version or 'N/A'}, verified={profile.cuda_inference_verified})"
            if profile.gpu_model
            else "None detected"
        )
        lines = [
            "Detected System Hardware:",
            f"  OS / Arch       : {profile.os_name} {profile.os_version} ({profile.architecture})",
            f"  CPU             : {profile.cpu_model} ({profile.cpu_cores_physical}P / {profile.cpu_cores_logical}L cores)",
            f"  RAM             : {profile.available_ram_gb:.2f} GB available / {profile.total_ram_gb:.2f} GB total",
            f"  GPU             : {gpu_line}",
            f"  Disk Free       : {profile.disk_free_gb:.2f} GB",
            f"  Assessment Tier : {profile.tier.upper()} (recommended device: {profile.recommended_device})",
        ]
        for note in profile.assessment_notes:
            lines.append(f"  Note            : {note}")
        return "\n".join(lines)

    @staticmethod
    def _format_recommendation(idx: int, rec: ModelRecommendation) -> str:
        return (
            f"  [{idx}] {rec.tier_label}: {rec.model_name}\n"
            f"      Parameters : {rec.parameter_count} | Quantization: {rec.quantization}\n"
            f"      Download   : ~{rec.download_size_gb:.1f} GB | Context: {rec.context_length} tokens\n"
            f"      Est. RAM   : ~{rec.estimated_ram_gb:.2f} GB | Est. VRAM: ~{rec.estimated_vram_gb:.2f} GB (approx.)\n"
            f"      Backend    : {rec.inference_backend} ({rec.device})\n"
            f"      Note       : {rec.compatibility}"
        )

    def _setup_cloud(
        self,
        *,
        input_fn: Callable[[str], str],
        secret_fn: Callable[[str], str],
        print_fn: Callable[[str], None],
    ) -> LLMConfig:
        providers = list(CLOUD_PROVIDERS.values())
        print_fn("\nSupported Cloud Providers:")
        for idx, spec in enumerate(providers, start=1):
            print_fn(f"  [{idx}] {spec.name} ({spec.default_model})")

        choice = input_fn(f"\nSelect provider [1-{len(providers)}] (default 1): ").strip() or "1"
        try:
            selected = providers[max(0, min(len(providers) - 1, int(choice) - 1))]
        except ValueError:
            selected = providers[0]

        base_url = selected.base_url
        if selected.id == "custom":
            custom_url = input_fn(f"Enter OpenAI-compatible base URL [{base_url}]: ").strip()
            if custom_url:
                base_url = custom_url

        if selected.models:
            print_fn(f"\nAvailable models for {selected.name}: {', '.join(selected.models)}")
        model = input_fn(f"Model name [{selected.default_model}]: ").strip() or selected.default_model

        while True:
            api_key = secret_fn(f"Enter API key for {selected.name} (input hidden): ").strip()
            if not api_key:
                print_fn("[ERROR] API key cannot be empty.")
                continue

            print_fn("[INFO] Validating API key and testing connection...")
            ok, msg = self.credential_validator(
                base_url=base_url,
                api_key=api_key,
                model=model,
            )
            if ok:
                print_fn(f"[SUCCESS] {msg}")
                break

            print_fn(f"[ERROR] {msg}")
            retry = input_fn("Retry with another key/model? [Y/n]: ").strip().lower()
            if retry in {"n", "no"}:
                raise RuntimeError(f"Cloud setup aborted: {msg}")
            new_model = input_fn(f"Model name [{model}]: ").strip()
            if new_model:
                model = new_model

        cred_ref = self.config_manager.store_api_key(selected.id, api_key)
        config = LLMConfig(
            provider_type="cloud",
            cloud_provider=selected.id,
            cloud_base_url=base_url,
            cloud_model=model,
            credential_ref=cred_ref,
        )
        self.config_manager.save(config)
        print_fn(f"[SUCCESS] Saved Cloud LLM configuration ({selected.id}: {model}).")
        return config

    def _setup_local(
        self,
        *,
        input_fn: Callable[[str], str],
        print_fn: Callable[[str], None],
    ) -> LLMConfig:
        print_fn("\n[INFO] Detecting system hardware and inference compatibility...")
        profile = self.hardware_detector()
        print_fn("\n" + self._format_hardware_summary(profile))

        recommendations = self.recommender(profile)
        if recommendations:
            print_fn("\nRecommended Local Models (estimates are approximate, not guaranteed):")
            for idx, rec in enumerate(recommendations, start=1):
                print_fn(self._format_recommendation(idx, rec))
            custom_idx = len(recommendations) + 1
            print_fn(f"  [{custom_idx}] Custom Hugging Face Model ID (download or use existing in models/)")
            sel = input_fn(f"\nSelect an option [1-{custom_idx}] (default 1): ").strip() or "1"
        else:
            print_fn("\n[WARNING] No catalog models fit within currently free RAM/VRAM/disk.")
            custom_opt = input_fn("Enter a custom Hugging Face model ID anyway (or press Enter to cancel): ").strip()
            if not custom_opt:
                raise RuntimeError(
                    "No local models fit within your currently available RAM/VRAM or free disk space. "
                    "Free up memory/disk space or choose Option 1 (Cloud LLM)."
                )
            sel = "custom"
            custom_model_id = custom_opt

        chosen_model_name = ""
        chosen_dl_size = 1.0
        chosen_device = profile.recommended_device
        chosen_quant = "4-bit NF4 (bitsandbytes)" if (chosen_device == "cuda" and profile.bitsandbytes_available) else "FP16/FP32"
        chosen_backend = "transformers+bitsandbytes" if "4-bit" in chosen_quant else "transformers"
        chosen_ctx = 4096

        if recommendations and sel != "custom":
            try:
                idx_num = int(sel)
            except ValueError:
                idx_num = 1
            if idx_num == len(recommendations) + 1:
                custom_model_id = input_fn("Enter Hugging Face model ID (e.g. Qwen/Qwen2.5-Coder-0.5B-Instruct): ").strip()
                if not custom_model_id:
                    raise RuntimeError("Model ID cannot be empty.")
                chosen_model_name = custom_model_id
            else:
                chosen = recommendations[max(0, min(len(recommendations) - 1, idx_num - 1))]
                chosen_model_name = chosen.model_name
                chosen_dl_size = chosen.download_size_gb
                chosen_device = chosen.device
                chosen_quant = chosen.quantization
                chosen_backend = chosen.inference_backend
                chosen_ctx = chosen.context_length
        else:
            chosen_model_name = custom_model_id

        target_dir = model_dir_for(chosen_model_name)
        existing_ok, _ = verify_local_model(target_dir)
        overwrite = False

        if existing_ok:
            print_fn(f"\n[INFO] Model already exists and is verified at: {target_dir}")
            ow = input_fn("Re-download and overwrite existing model? [y/N]: ").strip().lower()
            overwrite = ow in {"y", "yes"}
        else:
            print_fn(
                f"\nReady to download '{chosen_model_name}' "
                f"(~{chosen_dl_size:.1f} GB) into '{target_dir}'."
            )
            confirm = input_fn("Proceed with download? [Y/n]: ").strip().lower()
            if confirm in {"n", "no"}:
                raise RuntimeError("Local model download cancelled by user.")

        ok, dl_msg, model_path = self.model_downloader(
            chosen_model_name,
            estimated_size_gb=chosen_dl_size,
            overwrite=overwrite,
        )
        if not ok or model_path is None:
            raise RuntimeError(dl_msg)
        print_fn(f"[SUCCESS] {dl_msg}")

        provider = self.local_provider_cls(
            model_name=chosen_model_name,
            model_path=model_path,
            device_preference=chosen_device,
            quantization=chosen_quant,
            context_length=chosen_ctx,
        )
        print_fn("[INFO] Verifying model loading and sample generation...")
        gen_ok, gen_msg = provider.test_generation()
        if not gen_ok:
            raise RuntimeError(f"Model verification failed: {gen_msg}")
        print_fn(f"[SUCCESS] {gen_msg}")

        config = LLMConfig(
            provider_type="local",
            local_model_name=chosen_model_name,
            local_model_path=str(model_path),
            inference_backend=chosen_backend,
            context_length=chosen_ctx,
            device_preference=chosen_device,
            quantization=chosen_quant,
        )
        self.config_manager.save(config)
        print_fn(f"[SUCCESS] Saved Local LLM configuration ({chosen_model_name}).")
        return config

    def run_setup_wizard(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        secret_fn: Callable[[str], str] = getpass.getpass,
        print_fn: Callable[[str], None] = print,
    ) -> LLMConfig:
        """Interactive first-launch or reconfiguration wizard."""
        print_fn("\n" + "=" * 68)
        print_fn("Welcome to RepoMIND!")
        print_fn("=" * 68)
        print_fn("Choose how you want to run your AI assistant:\n")
        print_fn("[1] Cloud LLM — Use an API key")
        print_fn("[2] Local LLM — Download and run a model on your computer")

        while True:
            choice = input_fn("\nSelect an option [1-2]: ").strip()
            if choice == "1":
                return self._setup_cloud(
                    input_fn=input_fn,
                    secret_fn=secret_fn,
                    print_fn=print_fn,
                )
            if choice == "2":
                return self._setup_local(
                    input_fn=input_fn,
                    print_fn=print_fn,
                )
            print_fn("Please enter 1 or 2.")

    def ensure_configured(
        self,
        *,
        interactive: bool = True,
        input_fn: Callable[[str], str] = input,
        secret_fn: Callable[[str], str] = getpass.getpass,
        print_fn: Callable[[str], None] = print,
    ) -> tuple[LLMConfig, LLMProvider]:
        """Load valid saved config or run the setup/recovery wizard."""
        saved = self.config_manager.load()
        if saved is not None:
            valid, msg = self.validate_saved_config(saved)
            if valid:
                return saved, self.build_provider(saved)
            print_fn(f"\n[WARNING] Saved LLM configuration needs attention: {msg}")
            if not interactive:
                raise RuntimeError(
                    f"Invalid saved LLM configuration: {msg}. Run 'python main.py setup' to reconfigure."
                )
            config = self.run_setup_wizard(
                input_fn=input_fn,
                secret_fn=secret_fn,
                print_fn=print_fn,
            )
            return config, self.build_provider(config)

        if interactive:
            config = self.run_setup_wizard(
                input_fn=input_fn,
                secret_fn=secret_fn,
                print_fn=print_fn,
            )
            return config, self.build_provider(config)

        # Non-interactive backward compatibility if an API key is already in .env/env.
        fallback_key = self.config_manager.resolve_api_key(None)
        if fallback_key:
            import os

            cfg = LLMConfig(
                provider_type="cloud",
                cloud_base_url=os.getenv("LLM_BASE_URL") or os.getenv("LLAMA_BASE_URL") or "https://api.groq.com/openai/v1",
                cloud_model=os.getenv("LLM_MODEL") or os.getenv("LLAMA_MODEL") or "llama-3.3-70b-versatile",
            )
            return cfg, self.build_provider(cfg)

        raise RuntimeError(
            "RepoMIND LLM is not configured. Run 'python main.py setup' or launch interactive mode."
        )


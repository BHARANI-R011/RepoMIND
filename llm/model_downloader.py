"""Trusted local model download, disk checks, and integrity verification."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


DEFAULT_MODELS_DIR = Path("models")


def model_dir_for(model_name: str, models_root: str | Path = DEFAULT_MODELS_DIR) -> Path:
    """Return deterministic local subdirectory inside models/ for a repo ID."""
    safe_name = model_name.strip().replace("/", "--").replace("\\", "--")
    return Path(models_root) / safe_name


def verify_local_model(model_dir: str | Path) -> tuple[bool, str]:
    """Verify that config.json and non-empty model weights exist locally."""
    root = Path(model_dir)
    if not root.is_dir():
        return False, f"Model directory does not exist: {root}"

    config_file = root / "config.json"
    if not config_file.is_file():
        return False, f"Missing config.json in {root}. Download may be incomplete."

    try:
        json.loads(config_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Corrupted config.json in {root}: {exc}"

    weight_files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in {".safetensors", ".bin"}
        and p.stat().st_size > 0
    ]
    if not weight_files:
        return False, f"No valid model weight files (.safetensors/.bin) found in {root}."

    return True, f"Verified {len(weight_files)} weight file(s) in {root}."


def check_disk_space(
    required_gb: float,
    target_dir: str | Path = DEFAULT_MODELS_DIR,
) -> tuple[bool, float]:
    """Check whether sufficient free disk space exists (includes 1 GB buffer)."""
    path = Path(target_dir)
    check_path = path if path.exists() else Path(os.getcwd())
    free_gb = shutil.disk_usage(check_path).free / (1024 ** 3)
    return free_gb >= (required_gb + 1.0), round(free_gb, 2)


def download_model(
    model_name: str,
    *,
    estimated_size_gb: float = 1.0,
    models_root: str | Path = DEFAULT_MODELS_DIR,
    overwrite: bool = False,
    downloader_fn: Any = None,
) -> tuple[bool, str, Path | None]:
    """Download a Hugging Face model into models/ with disk checks & verification.

    Never overwrites an existing verified model unless `overwrite=True`.
    """
    target_dir = model_dir_for(model_name, models_root=models_root)

    if target_dir.exists() and not overwrite:
        valid, msg = verify_local_model(target_dir)
        if valid:
            return True, f"Using existing verified model at {target_dir}.", target_dir

    enough_space, free_gb = check_disk_space(estimated_size_gb, models_root)
    if not enough_space:
        return (
            False,
            f"Insufficient disk space: {free_gb:.2f} GB free, need ~{estimated_size_gb + 1.0:.2f} GB.",
            None,
        )

    target_dir.parent.mkdir(parents=True, exist_ok=True)

    try:
        if downloader_fn is None:
            from huggingface_hub import snapshot_download

            downloader_fn = snapshot_download

        downloader_fn(
            repo_id=model_name,
            local_dir=str(target_dir),
        )
    except OSError as exc:
        return False, f"Disk or I/O error during download: {exc}", None
    except Exception as exc:
        return (
            False,
            f"Model download failed for '{model_name}': {exc}. "
            "Check your internet connection or Hugging Face access and retry (downloads resume automatically).",
            None,
        )

    valid, verify_msg = verify_local_model(target_dir)
    if not valid:
        return False, f"Downloaded files failed verification: {verify_msg}", None

    return True, f"Downloaded and verified '{model_name}' at {target_dir}.", target_dir


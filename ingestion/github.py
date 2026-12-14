import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from chunking.ast_chunker import IGNORED_DIRS, SUPPORTED_EXTENSIONS

SUPPORTED_SOURCE_EXTENSIONS = SUPPORTED_EXTENSIONS


def get_repo_name(repo_url: str) -> str:
    """Extract repository name from GitHub URL."""
    path = urlparse(repo_url).path.strip("/")
    if not path:
        raise ValueError("Invalid GitHub repository URL.")

    name = path.split("/")[-1]

    if name.endswith(".git"):
        name = name[:-4]

    return name


def collection_name_for_repo(owner: str, repo: str) -> str:
    """Build a valid ChromaDB collection name (3-63 chars) for owner/repo."""
    raw = f"{owner}__{repo}"
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", raw).strip("_-")
    if len(sanitized) < 3:
        sanitized = f"repo_{sanitized}"
    return sanitized[:63].rstrip("_-") or "code_chunks"


def clone_repository(
    repo_url: str,
    output_dir: str = "data",
    refresh: bool = False,
) -> str:
    """
    Clone a GitHub repository into the data directory, optionally pulling updates.

    Returns:
        Path to the cloned repository.
    """
    repo_name = get_repo_name(repo_url)

    data_path = Path(output_dir)
    repo_path = data_path / repo_name

    data_path.mkdir(parents=True, exist_ok=True)

    if repo_path.exists():
        print(f"[INFO] Repository already exists: {repo_path}")
        if refresh:
            print(f"[INFO] Pulling latest changes in {repo_path}...")
            result = subprocess.run(
                ["git", "-C", str(repo_path), "pull", "--ff-only"],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                print("[SUCCESS] Repository updated.")
            else:
                print(f"[WARNING] Git pull skipped: {result.stderr.strip()}")
        return str(repo_path)

    print(f"[INFO] Cloning repository: {repo_url}")

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(repo_path)],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Git clone failed.") from exc

    print(f"[SUCCESS] Repository cloned to: {repo_path}")

    return str(repo_path)


def list_code_files(repo_path: str) -> list[str]:
    """Find supported source, config, and documentation files."""
    repo = Path(repo_path)

    if not repo.exists():
        raise FileNotFoundError(f"Repository not found: {repo}")

    code_files = []

    for path in repo.rglob("*"):
        if not path.is_file():
            continue

        if any(part in IGNORED_DIRS for part in path.parts):
            continue

        if path.suffix.lower() in SUPPORTED_SOURCE_EXTENSIONS:
            code_files.append(str(path))

    return sorted(code_files)


if __name__ == "__main__":
    print("GitHub Repository Ingestion")
    print("-" * 30)

    repo_url = input("Enter GitHub repository URL: ").strip()

    if not repo_url:
        print("[ERROR] Repository URL cannot be empty.")
        raise SystemExit(1)

    try:
        repo_path = clone_repository(repo_url)

        files = list_code_files(repo_path)

        print(f"\n[SUCCESS] Repository: {repo_path}")
        print(f"[INFO] Python/Java files found: {len(files)}")

        for file in files[:20]:
            print(f"  - {file}")

        if len(files) > 20:
            print(f"  ... and {len(files) - 20} more")

    except Exception as exc:
        print(f"[ERROR] {exc}")
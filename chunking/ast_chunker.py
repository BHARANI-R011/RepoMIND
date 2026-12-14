"""Repository AST chunking with portable, repository-relative chunk IDs."""

import hashlib
from pathlib import Path
from typing import Any

from parsing.python_parser import parse_python_file
from parsing.java_parser import parse_java_file
from parsing.js_ts_parser import parse_js_ts_file


SUPPORTED_EXTENSIONS = {
    ".py": "python",
    ".java": "java",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".md": "markdown",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".properties": "properties",
    ".xml": "xml",
}

MAX_TEXT_FILE_BYTES = 200_000
TEXT_CHUNK_LINES = 80
TEXT_CHUNK_OVERLAP = 10

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "target",
}


def _normalize_relative_path(file_path: str | Path) -> str:
    """Normalize a repository-relative path for cross-platform IDs."""
    text = str(file_path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text.lstrip("/")


def create_chunk_id(relative_path: str | Path, chunk: dict, index: int) -> str:
    """Create a deterministic ID from a repository-relative source path.

    The path passed to this function must be relative to the repository root.
    Do not pass an absolute checkout path, because it makes IDs differ between
    machines and separate clones of the same repository.
    """
    normalized_path = _normalize_relative_path(relative_path)
    unique_text = (
        f"{normalized_path}|"
        f"{chunk.get('type', '')}|"
        f"{chunk.get('name', '')}|"
        f"{chunk.get('class_name', '')}|"
        f"{chunk.get('start_line', 0)}|"
        f"{chunk.get('end_line', 0)}|"
        f"{index}"
    )
    return hashlib.sha256(unique_text.encode("utf-8")).hexdigest()[:16]


def _relative_file(path: Path, repo_root: str | Path | None) -> str:
    """Return a stable POSIX path for a file, relative to the repository root."""
    if repo_root is not None:
        resolved_path = path.resolve()
        resolved_root = Path(repo_root).resolve()
        try:
            relative = resolved_path.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"Source file {resolved_path} is outside repository root {resolved_root}."
            ) from exc
        return relative.as_posix()

    # Backward-compatible standalone file parsing. Repository indexing always
    # passes repo_root, which avoids checkout-specific IDs and path collisions.
    if not path.is_absolute():
        return _normalize_relative_path(path)
    return path.name


def _parse_text_file(path: Path, language: str) -> list[dict]:
    """Chunk documentation or configuration files into line-bounded segments."""
    if path.stat().st_size > MAX_TEXT_FILE_BYTES:
        return []

    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    if not lines:
        return []

    chunk_type = "doc" if language == "markdown" else "config"
    chunks: list[dict] = []
    step = max(1, TEXT_CHUNK_LINES - TEXT_CHUNK_OVERLAP)

    for start_idx in range(0, len(lines), step):
        end_idx = min(start_idx + TEXT_CHUNK_LINES, len(lines))
        segment = "\n".join(lines[start_idx:end_idx]).strip()
        if segment:
            part_suffix = "" if start_idx == 0 and end_idx == len(lines) else f"#L{start_idx + 1}-{end_idx}"
            chunks.append(
                {
                    "type": chunk_type,
                    "name": f"{path.name}{part_suffix}",
                    "class_name": None,
                    "start_line": start_idx + 1,
                    "end_line": end_idx,
                    "code": segment,
                    "file": str(path),
                    "language": language,
                }
            )
        if end_idx >= len(lines):
            break

    return chunks


def chunk_file(
    file_path: str,
    *,
    repo_root: str | Path | None = None,
) -> list[dict]:
    """Parse one supported source file and return normalized code chunks.

    When called as part of repository indexing, pass ``repo_root`` so both
    chunk IDs and file metadata are independent of the absolute checkout path.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Source path is not a file: {file_path}")

    extension = path.suffix.lower()
    if extension == ".py":
        chunks = parse_python_file(str(path))
    elif extension == ".java":
        chunks = parse_java_file(str(path))
    elif extension in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
        chunks = parse_js_ts_file(str(path))
    elif extension in SUPPORTED_EXTENSIONS:
        chunks = _parse_text_file(path, SUPPORTED_EXTENSIONS[extension])
    else:
        return []

    relative_file = _relative_file(path, repo_root)
    normalized_chunks = []
    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = create_chunk_id(relative_file, chunk, index)
        chunk["relative_file"] = relative_file
        # Chroma metadata and citations should use repository-relative paths,
        # not absolute paths from this machine's checkout.
        chunk["file"] = relative_file
        normalized_chunks.append(chunk)
    return normalized_chunks


def chunk_repository(repo_path: str, *, return_report: bool = False):
    """Parse a repository, reporting skipped files while preserving valid chunks.

    Default behavior returns a list of chunks for compatibility. With
    ``return_report=True``, returns ``(chunks, report)``. Chunk IDs are based on
    repository-relative paths and therefore remain stable across checkouts.
    """
    repo = Path(repo_path)
    if not repo.exists():
        raise FileNotFoundError(f"Repository not found: {repo_path}")
    if not repo.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repo_path}")

    repo_root = repo.resolve()
    source_files: list[Path] = []
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            source_files.append(path)
    source_files.sort(key=lambda p: p.relative_to(repo_root).as_posix())

    all_chunks: list[dict] = []
    skipped_files: list[dict[str, str]] = []
    parsed_files = 0

    for file_path in source_files:
        try:
            chunks = chunk_file(str(file_path), repo_root=repo_root)
            parsed_files += 1
            all_chunks.extend(chunks)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            relative_name = file_path.relative_to(repo_root).as_posix()
            skipped_files.append({"file": relative_name, "reason": reason})
            print(f"[WARNING] Skipped source file: {relative_name} ({reason})")

    all_chunks.sort(
        key=lambda chunk: (
            chunk.get("file", ""),
            chunk.get("start_line", 0),
            chunk.get("end_line", 0),
            chunk.get("name", ""),
        )
    )

    report: dict[str, Any] = {
        "repository": str(repo_root),
        "files_found": len(source_files),
        "files_parsed": parsed_files,
        "files_skipped": len(skipped_files),
        "skipped_files": skipped_files,
        "chunks_created": len(all_chunks),
    }
    print(
        "[SUMMARY] Source files found: {files_found}; parsed: {files_parsed}; "
        "skipped: {files_skipped}; chunks created: {chunks_created}.".format(**report)
    )

    if return_report:
        return all_chunks, report
    return all_chunks


if __name__ == "__main__":
    print("RepoMIND AST Chunker")
    print("-" * 30)
    repo_path = input("Enter repository path: ").strip()
    try:
        chunks, report = chunk_repository(repo_path, return_report=True)
        print(f"\n[SUCCESS] Created {len(chunks)} code chunks.\n")
        for chunk in chunks[:20]:
            print(
                f"{chunk['chunk_id']:16} | {chunk['language']:6} | "
                f"{chunk['type']:12} | {chunk['relative_file']} | {chunk['name']}"
            )
        if len(chunks) > 20:
            print(f"\n... and {len(chunks) - 20} more chunks.")
        if report["files_skipped"]:
            print("\n[INFO] Skipped files:")
            for item in report["skipped_files"]:
                print(f"  - {item['file']}: {item['reason']}")
    except Exception as exc:
        print(f"[ERROR] {exc}")

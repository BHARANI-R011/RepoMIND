"""Lightweight AST-style chunker for TypeScript and JavaScript files."""

from __future__ import annotations

import re
from pathlib import Path


_DECL_PATTERNS = [
    ("interface", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)\b")),
    ("type", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\b")),
    ("class", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b")),
    ("function", re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*[<(]")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=>")),
]

_DEFAULT_BLOCK_LINES = 80
_DEFAULT_BLOCK_OVERLAP = 10


def _find_brace_end(lines: list[str], start_idx: int) -> int:
    """Find 0-based inclusive end line index by tracking brace depth."""
    depth = 0
    seen_open = False
    in_block_comment = False

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        i = 0
        n = len(line)
        in_str: str | None = None

        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""

            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue

            if in_str is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue

            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in {'"', "'", "`"}:
                in_str = ch
                i += 1
                continue

            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}" and seen_open:
                depth -= 1
                if depth == 0:
                    return idx
            i += 1

        # Single-line type alias or expression without braces
        if not seen_open and line.rstrip().endswith(";"):
            return idx

    return min(len(lines) - 1, start_idx + _DEFAULT_BLOCK_LINES - 1)


def parse_js_ts_file(file_path: str) -> list[dict]:
    """Parse a JS/TS/JSX/TSX file into class, interface, type, function, and module chunks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower()
    if ext not in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
        raise ValueError(f"Unsupported JS/TS extension: {ext}")

    language = "typescript" if ext in {".ts", ".tsx"} else "javascript"
    source = path.read_text(encoding="utf-8", errors="replace")
    lines = source.splitlines()
    if not lines:
        return []

    chunks: list[dict] = []
    covered: set[int] = set()
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        matched = None
        for kind, pattern in _DECL_PATTERNS:
            m = pattern.match(line)
            if m:
                matched = (kind, m.group(1))
                break

        if matched is None:
            idx += 1
            continue

        kind, name = matched
        end_idx = _find_brace_end(lines, idx)
        code = "\n".join(lines[idx:end_idx + 1]).strip()
        if code:
            chunks.append({
                "type": kind,
                "name": name,
                "class_name": name if kind in {"class", "interface"} else None,
                "start_line": idx + 1,
                "end_line": end_idx + 1,
                "code": code,
                "file": str(path),
                "language": language,
            })
            covered.update(range(idx, end_idx + 1))
        idx = end_idx + 1

    # Fallback: if no top-level declarations matched, chunk in line-bounded segments
    if not chunks:
        step = max(1, _DEFAULT_BLOCK_LINES - _DEFAULT_BLOCK_OVERLAP)
        for start_idx in range(0, len(lines), step):
            end_idx = min(start_idx + _DEFAULT_BLOCK_LINES, len(lines))
            segment = "\n".join(lines[start_idx:end_idx]).strip()
            if segment:
                suffix = "" if (start_idx == 0 and end_idx == len(lines)) else f"#L{start_idx + 1}-{end_idx}"
                chunks.append({
                    "type": "module",
                    "name": f"{path.name}{suffix}",
                    "class_name": None,
                    "start_line": start_idx + 1,
                    "end_line": end_idx,
                    "code": segment,
                    "file": str(path),
                    "language": language,
                })
            if end_idx >= len(lines):
                break

    return chunks

"""Automated static bug, error, and project-check detector for RepoMIND repositories."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chunking.ast_chunker import IGNORED_DIRS, SUPPORTED_EXTENSIONS


@dataclass
class DetectedIssue:
    severity: str  # "error", "warning", "info"
    category: str  # "syntax", "bug_pattern", "security", "test_failure", "build_error"
    file: str
    line: int
    title: str
    description: str
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_error_report(self) -> str:
        """Format issue as a structured report for RepoMINDAssistant.investigate_bug."""
        loc = f"{self.file}:{self.line}" if self.line > 0 else self.file
        parts = [
            f"[{self.severity.upper()}] {self.title} ({self.category})",
            f'File "{self.file}", line {max(1, self.line)}',
            f"Location: {loc}",
            f"Details: {self.description}",
        ]
        if self.snippet:
            parts.append(f"Code:\n{self.snippet}")
        return "\n".join(parts)


_SECRET_PATTERNS = [
    (re.compile(r"""(?:api_key|secret_key|password|token)\s*=\s*["'][A-Za-z0-9_\-]{16,}["']""", re.I),
     "Potential hardcoded secret/credential"),
    (re.compile(r"""\b(?:sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|ghp_[A-Za-z0-9]{30,}|gsk_[A-Za-z0-9]{20,})\b"""),
     "Hardcoded API key literal detected"),
]

_JS_TS_PATTERNS = [
    (re.compile(r"catch\s*\([^)]*\)\s*\{\s*\}"), "warning", "bug_pattern",
     "Empty catch block", "Swallowing exceptions silently can hide runtime failures."),
    (re.compile(r"\beval\s*\("), "error", "security",
     "Use of eval()", "eval() executes arbitrary code and is a security/injection risk."),
    (re.compile(r":\s*any\b"), "info", "bug_pattern",
     "Explicit 'any' type", "Using 'any' bypasses TypeScript type safety."),
]

_JAVA_PATTERNS = [
    (re.compile(r"catch\s*\([^)]*\)\s*\{\s*\}"), "warning", "bug_pattern",
     "Empty catch block", "Swallowing exceptions silently makes failures hard to trace."),
    (re.compile(r"\.printStackTrace\s*\("), "info", "bug_pattern",
     "Direct printStackTrace()", "Prefer structured logging over printStackTrace()."),
]


def resolve_repo_path_for_collection(collection_name: str, data_dir: str | Path = "data") -> Path | None:
    """Resolve the local checkout path corresponding to a Chroma collection name."""
    base = Path(data_dir)
    if not base.is_dir():
        return None

    # 1. data/repositories/<owner>/<repo>
    repos_dir = base / "repositories"
    if repos_dir.is_dir():
        for owner_dir in repos_dir.iterdir():
            if not owner_dir.is_dir():
                continue
            for repo_dir in owner_dir.iterdir():
                if not repo_dir.is_dir():
                    continue
                if f"{owner_dir.name}__{repo_dir.name}" == collection_name:
                    return repo_dir
                if repo_dir.name == collection_name:
                    return repo_dir

    # 2. Legacy layout: data/<repo>
    for child in base.iterdir():
        if child.is_dir() and child.name not in {"repositories", "chroma_db"}:
            if child.name == collection_name or collection_name.endswith(f"__{child.name}"):
                return child

    return None


def _scan_python_file(path: Path, rel_path: str, source: str) -> list[DetectedIssue]:
    issues: list[DetectedIssue] = []
    lines = source.splitlines()

    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        line_no = exc.lineno or 1
        snippet = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
        issues.append(DetectedIssue(
            severity="error",
            category="syntax",
            file=rel_path,
            line=line_no,
            title="Python SyntaxError",
            description=str(exc.msg),
            snippet=snippet,
        ))
        return issues

    for node in ast.walk(tree):
        # Bare except:
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            line_no = getattr(node, "lineno", 1)
            issues.append(DetectedIssue(
                severity="warning",
                category="bug_pattern",
                file=rel_path,
                line=line_no,
                title="Bare 'except:' clause",
                description="Catches SystemExit and KeyboardInterrupt; catch a specific exception type.",
                snippet=lines[line_no - 1] if 0 < line_no <= len(lines) else "",
            ))

        # Mutable default arguments
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    line_no = getattr(node, "lineno", 1)
                    issues.append(DetectedIssue(
                        severity="warning",
                        category="bug_pattern",
                        file=rel_path,
                        line=line_no,
                        title=f"Mutable default argument in '{node.name}'",
                        description="Mutable default values are shared across calls; use None and initialize inside the function.",
                        snippet=lines[line_no - 1] if 0 < line_no <= len(lines) else "",
                    ))
                    break

        # Dangerous eval / exec
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
            line_no = getattr(node, "lineno", 1)
            issues.append(DetectedIssue(
                severity="warning",
                category="security",
                file=rel_path,
                line=line_no,
                title=f"Use of {node.func.id}()",
                description=f"Dynamic execution via {node.func.id}() can introduce security or stability risks.",
                snippet=lines[line_no - 1] if 0 < line_no <= len(lines) else "",
            ))

    return issues


def _strip_c_style_comments(source: str) -> list[str]:
    """Replace // and /* */ comments with spaces while preserving line numbers."""
    out: list[str] = []
    i = 0
    n = len(source)
    state = "normal"
    quote = ""

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if state == "normal":
            if ch == "/" and nxt == "/":
                state = "line_comment"
                out.append("  ")
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block_comment"
                out.append("  ")
                i += 2
                continue
            if ch in {'"', "'", "`"}:
                state = "string"
                quote = ch
            out.append(ch)
            i += 1
        elif state == "line_comment":
            if ch == "\n":
                state = "normal"
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "normal"
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif state == "string":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(source[i + 1])
                i += 2
            elif ch == quote:
                state = "normal"
                i += 1
            else:
                i += 1

    return "".join(out).splitlines()


def _scan_regex_patterns(
    rel_path: str,
    lines: list[str],
    patterns: list[tuple[re.Pattern[str], str, str, str, str]],
    *,
    raw_lines: list[str] | None = None,
) -> list[DetectedIssue]:
    issues: list[DetectedIssue] = []
    source_lines = raw_lines or lines
    for idx, line in enumerate(lines, start=1):
        for pat, sev, cat, title, desc in patterns:
            if pat.search(line):
                snippet = source_lines[idx - 1].strip() if idx - 1 < len(source_lines) else line.strip()
                issues.append(DetectedIssue(
                    severity=sev,
                    category=cat,
                    file=rel_path,
                    line=idx,
                    title=title,
                    description=desc,
                    snippet=snippet,
                ))
    return issues


def scan_repository(repo_path: str | Path, max_files: int = 1000) -> dict[str, Any]:
    """Scan a repository for syntax errors, common bug patterns, and security risks."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_path}")

    issues: list[DetectedIssue] = []
    files_scanned = 0

    for path in sorted(root.rglob("*")):
        if files_scanned >= max_files:
            break
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue

        files_scanned += 1
        rel_path = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        lines = source.splitlines()

        if ext == ".py":
            issues.extend(_scan_python_file(path, rel_path, source))
        elif ext in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
            code_lines = _strip_c_style_comments(source)
            issues.extend(_scan_regex_patterns(rel_path, code_lines, _JS_TS_PATTERNS, raw_lines=lines))
        elif ext == ".java":
            code_lines = _strip_c_style_comments(source)
            issues.extend(_scan_regex_patterns(rel_path, code_lines, _JAVA_PATTERNS, raw_lines=lines))

        # Secret checks across code files (skip .md / tests)
        if ext not in {".md"} and "/tests/" not in f"/{rel_path}" and not rel_path.startswith("tests/"):
            for idx, line in enumerate(lines, start=1):
                for sec_pat, sec_title in _SECRET_PATTERNS:
                    if sec_pat.search(line):
                        issues.append(DetectedIssue(
                            severity="error",
                            category="security",
                            file=rel_path,
                            line=idx,
                            title=sec_title,
                            description="Avoid hardcoding credentials in source files; use environment variables.",
                            snippet=line.strip()[:120],
                        ))

    severity_rank = {"error": 0, "warning": 1, "info": 2}
    issues.sort(key=lambda item: (severity_rank.get(item.severity, 3), item.file, item.line))

    return {
        "repository": str(root),
        "files_scanned": files_scanned,
        "total_issues": len(issues),
        "errors": sum(1 for i in issues if i.severity == "error"),
        "warnings": sum(1 for i in issues if i.severity == "warning"),
        "info": sum(1 for i in issues if i.severity == "info"),
        "issues": [i.to_dict() for i in issues],
    }


def run_project_checks(repo_path: str | Path, timeout: int = 60) -> dict[str, Any]:
    """Auto-detect project tooling (pytest, pnpm/npm typecheck, maven/gradle) and run checks."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return {"ran": False, "passed": False, "command": "", "output": f"Directory not found: {repo_path}"}

    cmd: list[str] | None = None
    if (root / "package.json").is_file():
        runner = "pnpm.cmd" if (root / "pnpm-lock.yaml").is_file() else "npm.cmd"
        pkg_text = (root / "package.json").read_text(encoding="utf-8", errors="replace")
        if '"typecheck"' in pkg_text:
            cmd = [runner, "run", "typecheck"]
        elif '"test"' in pkg_text:
            cmd = [runner, "test"]
    elif (root / "pyproject.toml").is_file() or (root / "pytest.ini").is_file() or (root / "tests").is_dir():
        cmd = [sys.executable, "-m", "pytest", "-q"]
    elif (root / "pom.xml").is_file():
        mvnw = root / ("mvnw.cmd" if sys.platform.startswith("win") else "mvnw")
        cmd = [str(mvnw) if mvnw.is_file() else "mvn", "test-compile"]

    if not cmd:
        return {
            "ran": False,
            "passed": True,
            "command": "",
            "output": "No automated test/typecheck command detected for this repository.",
        }

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        return {
            "ran": True,
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "command": " ".join(cmd),
            "output": combined or "(no output)",
        }
    except subprocess.TimeoutExpired:
        return {
            "ran": True,
            "passed": False,
            "returncode": -1,
            "command": " ".join(cmd),
            "output": f"Check timed out after {timeout}s.",
        }
    except Exception as exc:
        return {
            "ran": False,
            "passed": False,
            "command": " ".join(cmd),
            "output": f"Failed to run check: {exc}",
        }

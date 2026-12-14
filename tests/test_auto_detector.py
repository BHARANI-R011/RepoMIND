"""Unit tests for automated static bug and error detection."""

from pathlib import Path

from qa.auto_detector import resolve_repo_path_for_collection, scan_repository


def test_scan_repository_detects_syntax_bug_patterns_and_secrets(tmp_path: Path):
    (tmp_path / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (tmp_path / "buggy.py").write_text(
        "def add_item(x, items=[]):\n"
        "    try:\n"
        "        items.append(x)\n"
        "    except:\n"
        "        pass\n"
        "    return items\n",
        encoding="utf-8",
    )
    (tmp_path / "client.ts").write_text(
        "const token = 'sk-abcdefghijklmnopqrstuvwxyz123456';\n"
        "export function run(x: any) {\n"
        "  try { return x; } catch (e) {}\n"
        "}\n",
        encoding="utf-8",
    )

    report = scan_repository(tmp_path)
    assert report["files_scanned"] == 3
    assert report["errors"] >= 2  # Python SyntaxError + hardcoded secret
    assert report["warnings"] >= 3  # mutable default, bare except, empty catch

    titles = {issue["title"] for issue in report["issues"]}
    assert "Python SyntaxError" in titles
    assert "Bare 'except:' clause" in titles
    assert "Mutable default argument in 'add_item'" in titles
    assert "Empty catch block" in titles


def test_resolve_repo_path_for_collection(tmp_path: Path):
    repo_dir = tmp_path / "repositories" / "owner" / "my-repo"
    repo_dir.mkdir(parents=True)

    resolved = resolve_repo_path_for_collection("owner__my-repo", data_dir=tmp_path)
    assert resolved == repo_dir


def test_scan_repository_ignores_patterns_inside_comments(tmp_path: Path):
    (tmp_path / "score.mjs").write_text(
        "// Pure parts of the M2 eval (bench/m2/eval.mjs)\n"
        "/* eval('should be ignored') catch (e) {} */\n"
        "export function score(x) { return x + 1; }\n",
        encoding="utf-8",
    )
    report = scan_repository(tmp_path)
    assert report["total_issues"] == 0

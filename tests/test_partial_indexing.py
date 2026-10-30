from pathlib import Path

from chunking.ast_chunker import chunk_repository


def test_invalid_python_is_reported_and_valid_python_java_are_kept(tmp_path: Path, capsys):
    (tmp_path / "good.py").write_text(
        "class PyGood:\n    def hello(self):\n        return 42\n",
        encoding="utf-8",
    )
    (tmp_path / "GoodJava.java").write_text(
        "public class GoodJava {\n"
        "    public void hello() {\n"
        '        System.out.println("ok");\n'
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "broken.py").write_text(
        "def broken(:\n    return 1\n",
        encoding="utf-8",
    )

    chunks, report = chunk_repository(str(tmp_path), return_report=True)

    assert report["files_found"] == 3
    assert report["files_parsed"] == 2
    assert report["files_skipped"] == 1
    assert len(report["skipped_files"]) == 1
    assert Path(report["skipped_files"][0]["file"]).name == "broken.py"
    assert "SyntaxError" in report["skipped_files"][0]["reason"] or "Could not parse" in report["skipped_files"][0]["reason"]
    assert report["chunks_created"] == len(chunks)
    assert any(c.get("name") == "PyGood" for c in chunks)
    assert any(c.get("name") == "GoodJava" for c in chunks)

    output = capsys.readouterr().out
    assert "[WARNING] Skipped source file:" in output
    assert "broken.py" in output
    assert "skipped: 1" in output


def test_all_invalid_files_return_empty_chunks_and_report_failures(tmp_path: Path):
    (tmp_path / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

    chunks, report = chunk_repository(str(tmp_path), return_report=True)

    assert chunks == []
    assert report["files_found"] == 1
    assert report["files_parsed"] == 0
    assert report["files_skipped"] == 1
    assert report["chunks_created"] == 0

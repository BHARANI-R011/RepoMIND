"""Unit tests for Priority 1 parsing and chunking improvements."""

from pathlib import Path

from chunking.ast_chunker import chunk_repository
from parsing.java_parser import parse_java_file
from parsing.python_parser import parse_python_file


def test_python_class_skeleton_excludes_method_bodies_and_keeps_decorators(tmp_path: Path):
    source = '''\
DEFAULT_TIMEOUT = 30

@route("/items")
def list_items():
    return ["a", "b"]

class ItemService:
    """Service for items."""
    retries = 3

    @property
    def count(self):
        secret_impl = 42
        return secret_impl
'''
    py_file = tmp_path / "service.py"
    py_file.write_text(source, encoding="utf-8")

    chunks = parse_python_file(str(py_file))

    module_chunk = next(c for c in chunks if c["type"] == "module")
    assert "DEFAULT_TIMEOUT = 30" in module_chunk["code"]

    fn_chunk = next(c for c in chunks if c["type"] == "function" and c["name"] == "list_items")
    assert '@route("/items")' in fn_chunk["code"]
    assert fn_chunk["start_line"] == 3

    cls_chunk = next(c for c in chunks if c["type"] == "class" and c["name"] == "ItemService")
    assert '"""Service for items."""' in cls_chunk["code"]
    assert "retries = 3" in cls_chunk["code"]
    assert "@property" in cls_chunk["code"]
    assert "def count(self):" in cls_chunk["code"]
    assert "secret_impl" not in cls_chunk["code"]

    method_chunk = next(c for c in chunks if c["type"] == "method" and c["name"] == "count")
    assert "@property" in method_chunk["code"]
    assert "secret_impl = 42" in method_chunk["code"]


def test_java_class_skeleton_and_annotations_javadoc(tmp_path: Path):
    source = '''\
package com.example;

/**
 * Owner controller.
 */
@RestController
public class OwnerController {
    private final String prefix = "owners";

    /**
     * Show owner details.
     */
    @GetMapping("/owners")
    public String showOwner() {
        String internalBody = "secret_java_body";
        return internalBody;
    }
}
'''
    java_file = tmp_path / "OwnerController.java"
    java_file.write_text(source, encoding="utf-8")

    chunks = parse_java_file(str(java_file))

    cls_chunk = next(c for c in chunks if c["type"] == "class" and c["name"] == "OwnerController")
    assert "@RestController" in cls_chunk["code"]
    assert "Owner controller." in cls_chunk["code"]
    assert "prefix" in cls_chunk["code"]
    assert "showOwner()" in cls_chunk["code"]
    assert "secret_java_body" not in cls_chunk["code"]

    method_chunk = next(c for c in chunks if c["type"] == "method" and c["name"] == "showOwner")
    assert "@GetMapping" in method_chunk["code"]
    assert "Show owner details." in method_chunk["code"]
    assert "secret_java_body" in method_chunk["code"]


def test_chunk_repository_indexes_markdown_and_config_files(tmp_path: Path):
    (tmp_path / "README.md").write_text("# CodeRAG\n\nRepository intelligence.\n", encoding="utf-8")
    (tmp_path / "application.properties").write_text("server.port=8080\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def main():\n    return 1\n", encoding="utf-8")

    chunks, report = chunk_repository(str(tmp_path), return_report=True)
    assert report["files_found"] == 3
    assert report["files_parsed"] == 3
    assert any(c["type"] == "doc" and c["language"] == "markdown" for c in chunks)
    assert any(c["type"] == "config" and c["language"] == "properties" for c in chunks)
    assert any(c["type"] == "function" and c["name"] == "main" for c in chunks)


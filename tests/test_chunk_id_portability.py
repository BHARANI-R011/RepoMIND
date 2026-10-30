from pathlib import Path

from chunking.ast_chunker import chunk_repository


def _write_fixture(root: Path) -> None:
    (root / "src").mkdir(parents=True)
    (root / "src" / "module.py").write_text(
        "class Example:\n"
        "    def method(self):\n"
        "        return 1\n"
        "\n"
        "def helper():\n"
        "    return 2\n",
        encoding="utf-8",
    )
    (root / "src" / "Runner.java").write_text(
        "public class Runner {\n"
        "    public int run() {\n"
        "        return 3;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )


def _signature_map(chunks: list[dict]) -> dict[tuple, str]:
    return {
        (
            chunk["file"],
            chunk["type"],
            chunk["name"],
            chunk.get("class_name"),
            chunk["start_line"],
            chunk["end_line"],
            chunk["code"],
        ): chunk["chunk_id"]
        for chunk in chunks
    }


def test_same_fixture_has_same_ids_in_different_checkout_roots(tmp_path: Path):
    checkout_a = tmp_path / "checkout-a"
    checkout_b = tmp_path / "different" / "checkout-b"
    _write_fixture(checkout_a)
    _write_fixture(checkout_b)

    chunks_a = chunk_repository(str(checkout_a))
    chunks_b = chunk_repository(str(checkout_b))

    assert chunks_a
    assert chunks_b
    assert _signature_map(chunks_a) == _signature_map(chunks_b)
    assert all(not Path(chunk["file"]).is_absolute() for chunk in chunks_a)
    assert all(not Path(chunk["file"]).is_absolute() for chunk in chunks_b)
    assert {chunk["file"] for chunk in chunks_a} == {
        "src/module.py",
        "src/Runner.java",
    }


def test_same_symbol_in_different_relative_files_has_different_ids(tmp_path: Path):
    checkout = tmp_path / "repo"
    (checkout / "a").mkdir(parents=True)
    (checkout / "b").mkdir(parents=True)
    source = "def same_name():\n    return 1\n"
    (checkout / "a" / "module.py").write_text(source, encoding="utf-8")
    (checkout / "b" / "module.py").write_text(source, encoding="utf-8")

    chunks = chunk_repository(str(checkout))
    matching = [chunk for chunk in chunks if chunk["name"] == "same_name"]

    assert len(matching) == 2
    assert {chunk["file"] for chunk in matching} == {
        "a/module.py",
        "b/module.py",
    }
    assert len({chunk["chunk_id"] for chunk in matching}) == 2

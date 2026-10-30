from pathlib import Path

from parsing.java_parser import parse_java_file


def _method(chunks, name):
    matches = [
        chunk
        for chunk in chunks
        if chunk.get("type") == "method" and chunk.get("name") == name
    ]
    assert len(matches) == 1, f"Expected exactly one method chunk named {name!r}"
    return matches[0]


def test_java_method_boundaries_ignore_braces_in_strings_and_comments(tmp_path: Path):
    source = '''abstract class BoundaryCases {
    void bracesInStrings() {
        String open = "{";
        String close = "}";
        char brace = '}';
        // { } should not affect the method boundary
        /* { a block comment with } */
        System.out.println(open + close + brace);
    }
    void afterStringsAndComments() {
        System.out.println("next declaration");
    }
    abstract void abstractMethod();
    void afterAbstractMethod() {
        System.out.println("abstract boundary");
    }
}
'''
    path = tmp_path / "BoundaryCases.java"
    path.write_text(source, encoding="utf-8")

    chunks = parse_java_file(str(path))
    lines = source.splitlines()

    method = _method(chunks, "bracesInStrings")
    expected_end = next(i for i, line in enumerate(lines, 1) if line == "    }")
    assert method["end_line"] == expected_end
    assert method["code"].endswith("    }")
    assert "afterStringsAndComments" not in method["code"]

    abstract_method = _method(chunks, "abstractMethod")
    abstract_line = next(
        i for i, line in enumerate(lines, 1)
        if "abstract void abstractMethod();" in line
    )
    assert abstract_method["end_line"] == abstract_line
    assert abstract_method["code"].strip().endswith("abstract void abstractMethod();")
    assert "afterAbstractMethod" not in abstract_method["code"]


def test_java_text_block_braces_do_not_end_method_early(tmp_path: Path):
    source = '''class TextBlockCases {
    void textBlockMethod() {
        String message = """
            this text block contains { braces }
            and a closing brace } on another line
            """;
        if (message.length() > 0) {
            System.out.println(message);
        }
    }
    void afterTextBlock() {
        System.out.println("after");
    }
}
'''
    path = tmp_path / "TextBlockCases.java"
    path.write_text(source, encoding="utf-8")

    chunks = parse_java_file(str(path))
    lines = source.splitlines()

    method = _method(chunks, "textBlockMethod")
    expected_end = next(
        i for i, line in enumerate(lines, 1)
        if line == "    }" and i > next(
            j for j, text in enumerate(lines, 1) if "void textBlockMethod" in text
        )
    )
    assert method["end_line"] == expected_end
    assert '"""' in method["code"]
    assert "this text block contains { braces }" in method["code"]
    assert "afterTextBlock" not in method["code"]


def test_abstract_method_does_not_consume_next_declaration(tmp_path: Path):
    source = '''abstract class AbstractCases {
    abstract int value();
    int nextValue() {
        return 42;
    }
}
'''
    path = tmp_path / "AbstractCases.java"
    path.write_text(source, encoding="utf-8")

    chunks = parse_java_file(str(path))
    abstract_method = _method(chunks, "value")
    assert abstract_method["code"].strip() == "abstract int value();"
    assert abstract_method["end_line"] == 2

    next_method = _method(chunks, "nextValue")
    assert next_method["start_line"] == 3
    assert next_method["end_line"] == 5
    assert "abstract int value();" not in next_method["code"]

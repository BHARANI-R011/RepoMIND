"""Unit tests for TypeScript/JavaScript parser and CodeRAG JS/TS integration."""

from pathlib import Path

from chunking.ast_chunker import chunk_file
from parsing.js_ts_parser import parse_js_ts_file
from qa.assistant import CodeRAGAssistant


def test_parse_typescript_file_extracts_symbols(tmp_path: Path):
    ts_file = tmp_path / "sample.tsx"
    ts_file.write_text(
        """
export interface TutorProps {
  title: string;
}

export class TutorSession {
  start() {
    return "started";
  }
}

export async function fetchLesson(id: string) {
  return { id };
}

export const LessonCard = ({ title }: TutorProps) => {
  return <div>{title}</div>;
};
""".strip(),
        encoding="utf-8",
    )

    chunks = parse_js_ts_file(str(ts_file))
    names = {c["name"]: c for c in chunks}
    assert "TutorProps" in names
    assert names["TutorProps"]["type"] == "interface"
    assert "TutorSession" in names
    assert names["TutorSession"]["type"] == "class"
    assert "fetchLesson" in names
    assert names["fetchLesson"]["type"] == "function"
    assert "LessonCard" in names
    assert names["LessonCard"]["language"] == "typescript"


def test_chunk_file_and_js_stack_trace_extraction(tmp_path: Path):
    js_file = tmp_path / "app.js"
    js_file.write_text("function main() {\n  return 42;\n}\n", encoding="utf-8")

    chunks = chunk_file(str(js_file), repo_root=tmp_path)
    assert len(chunks) == 1
    assert chunks[0]["relative_file"] == "app.js"
    assert chunks[0]["language"] == "javascript"

    trace = "Error: boom\n    at main (src/app.ts:15:3)\n    at src/index.tsx:42:9"
    locs = CodeRAGAssistant._extract_stack_locations(trace)
    assert ("src/app.ts", 15) in locs
    assert ("src/index.tsx", 42) in locs

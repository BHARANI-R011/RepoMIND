import ast
from pathlib import Path


class PythonASTParser(ast.NodeVisitor):
    """Extract classes, methods, and functions with lexical scope awareness.

    A method is a function whose direct lexical parent is a class body.
    A function nested inside another function or method is reported as a
    ``function`` (not a method), with ``class_name=None``. Its lexical parent
    is available in ``parent_function`` for debugging and future retrieval.
    """

    def __init__(self, source: str, file_path: str):
        self.source = source
        self.file_path = file_path
        self.chunks: list[dict] = []
        # Scope entries are (kind, name), where kind is "class" or "function".
        self.scope_stack: list[tuple[str, str]] = []

    def _source_chunk(self, node: ast.AST) -> tuple[int, int, str]:
        start_line = getattr(node, "lineno", 1)
        end_line = getattr(node, "end_lineno", start_line) or start_line
        code = ast.get_source_segment(self.source, node) or ""
        return start_line, end_line, code

    def visit_ClassDef(self, node: ast.ClassDef):
        start_line, end_line, code = self._source_chunk(node)
        containing_class = next(
            (name for kind, name in reversed(self.scope_stack) if kind == "class"),
            None,
        )
        parent_function = next(
            (name for kind, name in reversed(self.scope_stack) if kind == "function"),
            None,
        )

        self.chunks.append(
            {
                "type": "class",
                "name": node.name,
                "class_name": node.name,
                "parent_class": containing_class,
                "parent_function": parent_function,
                "start_line": start_line,
                "end_line": end_line,
                "code": code,
                "file": self.file_path,
                "language": "python",
            }
        )

        self.scope_stack.append(("class", node.name))
        self.generic_visit(node)
        self.scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        start_line, end_line, code = self._source_chunk(node)
        direct_parent = self.scope_stack[-1] if self.scope_stack else None
        is_direct_method = direct_parent is not None and direct_parent[0] == "class"

        class_name = direct_parent[1] if is_direct_method else None
        parent_function = next(
            (name for kind, name in reversed(self.scope_stack) if kind == "function"),
            None,
        )

        self.chunks.append(
            {
                "type": "method" if is_direct_method else "function",
                "name": node.name,
                "class_name": class_name,
                "parent_function": parent_function,
                "start_line": start_line,
                "end_line": end_line,
                "code": code,
                "file": self.file_path,
                "language": "python",
            }
        )

        self.scope_stack.append(("function", node.name))
        self.generic_visit(node)
        self.scope_stack.pop()


def parse_python_file(file_path: str) -> list[dict]:
    """Parse a Python file into classes, methods, and nested functions."""

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if path.suffix.lower() != ".py":
        raise ValueError("The file must be a Python file.")

    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"Could not parse {file_path}: {exc}") from exc

    parser = PythonASTParser(source=source, file_path=str(path))
    parser.visit(tree)
    return sorted(
        parser.chunks,
        key=lambda item: (item["start_line"], -item["end_line"], item["type"], item["name"]),
    )


if __name__ == "__main__":
    print("Python AST Parser")
    print("-" * 30)
    file_path = input("Enter Python file path: ").strip()
    try:
        results = parse_python_file(file_path)
        print(f"\n[SUCCESS] Found {len(results)} code elements.\n")
        for item in results:
            owner = f"{item['class_name']}." if item["class_name"] else ""
            parent = f" (nested in {item['parent_function']})" if item.get("parent_function") else ""
            print(
                f"{item['type'].upper():10} {owner}{item['name']:30} "
                f"lines {item['start_line']}-{item['end_line']}{parent}"
            )
    except Exception as exc:
        print(f"[ERROR] {exc}")

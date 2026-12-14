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
        self.lines = source.splitlines()
        self.file_path = file_path
        self.chunks: list[dict] = []
        # Scope entries are (kind, name), where kind is "class" or "function".
        self.scope_stack: list[tuple[str, str]] = []

    @staticmethod
    def _decorator_start_line(node: ast.AST) -> int:
        start_line = getattr(node, "lineno", 1)
        for decorator in getattr(node, "decorator_list", []) or []:
            dec_line = getattr(decorator, "lineno", start_line)
            if dec_line < start_line:
                start_line = dec_line
        return start_line

    def _slice_lines(self, start_line: int, end_line: int) -> str:
        start = max(0, start_line - 1)
        end = min(len(self.lines), end_line)
        return "\n".join(self.lines[start:end])

    def _source_chunk(self, node: ast.AST) -> tuple[int, int, str]:
        start_line = self._decorator_start_line(node)
        end_line = getattr(node, "end_lineno", start_line) or start_line
        if self.lines:
            code = self._slice_lines(start_line, end_line)
        else:
            code = ast.get_source_segment(self.source, node) or ""
        return start_line, end_line, code

    def _build_class_skeleton(self, node: ast.ClassDef, start_line: int, end_line: int) -> str:
        """Build a concise class skeleton without duplicating full method bodies."""
        if not self.lines:
            return ast.get_source_segment(self.source, node) or ""

        # Header runs from first decorator (or `class`) down to the `class ...:` line.
        header_end = getattr(node, "lineno", start_line)
        # Handle multi-line class base lists by finding the first body statement.
        if node.body:
            first_stmt_start = self._decorator_start_line(node.body[0])
            header_end = max(header_end, first_stmt_start - 1)

        parts: list[str] = [self._slice_lines(start_line, header_end)]
        has_methods = any(
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            for stmt in node.body
        )
        if not has_methods:
            return self._slice_lines(start_line, end_line)

        for stmt in node.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                s_start = getattr(stmt, "lineno", 1)
                s_end = getattr(stmt, "end_lineno", s_start) or s_start
                parts.append(self._slice_lines(s_start, s_end))
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                s_start = getattr(stmt, "lineno", 1)
                s_end = getattr(stmt, "end_lineno", s_start) or s_start
                parts.append(self._slice_lines(s_start, s_end))
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                m_start = self._decorator_start_line(stmt)
                m_def_line = getattr(stmt, "lineno", m_start)
                if stmt.body:
                    body_first = getattr(stmt.body[0], "lineno", m_def_line + 1)
                    if body_first == m_def_line:
                        # One-liner method: keep only up to the ':' on m_def_line.
                        def_line_text = self._slice_lines(m_start, m_def_line)
                        colon_idx = def_line_text.rfind(":")
                        if colon_idx != -1:
                            parts.append(f"{def_line_text[:colon_idx + 1]} ...")
                        else:
                            parts.append(def_line_text)
                        continue
                    sig_end = max(m_def_line, body_first - 1)
                else:
                    sig_end = m_def_line
                sig_text = self._slice_lines(m_start, sig_end)
                indent = " " * (getattr(stmt, "col_offset", 4) + 4)
                parts.append(f"{sig_text}\n{indent}...")

        return "\n".join(part for part in parts if part.strip())

    def visit_ClassDef(self, node: ast.ClassDef):
        start_line = self._decorator_start_line(node)
        end_line = getattr(node, "end_lineno", start_line) or start_line
        code = self._build_class_skeleton(node, start_line, end_line)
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

    # Emit a module-level chunk for top-level imports, constants, docstrings,
    # and statements outside classes/functions.
    module_lines: list[str] = []
    module_start: int | None = None
    module_end: int | None = None
    for stmt in tree.body:
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        s_start = getattr(stmt, "lineno", 1)
        s_end = getattr(stmt, "end_lineno", s_start) or s_start
        if module_start is None or s_start < module_start:
            module_start = s_start
        if module_end is None or s_end > module_end:
            module_end = s_end
        module_lines.append(parser._slice_lines(s_start, s_end))

    if module_lines and module_start is not None and module_end is not None:
        parser.chunks.append(
            {
                "type": "module",
                "name": path.stem,
                "class_name": None,
                "parent_function": None,
                "start_line": module_start,
                "end_line": module_end,
                "code": "\n".join(module_lines),
                "file": str(path),
                "language": "python",
            }
        )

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

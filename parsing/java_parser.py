import javalang
from pathlib import Path


def _find_text_block_end(source: str, start: int) -> int | None:
    """Return the exclusive end of a Java text block starting at ``start``."""
    index = start + 3
    length = len(source)

    while index < length:
        if source.startswith('"""', index):
            # A quote triplet preceded by an odd number of backslashes is escaped.
            backslashes = 0
            previous = index - 1
            while previous >= 0 and source[previous] == "\\":
                backslashes += 1
                previous -= 1
            if backslashes % 2 == 0:
                return index + 3
        index += 1

    return None


def _mask_text_blocks_for_javalang(source: str) -> str:
    """
    Replace Java text blocks with a simple string literal for javalang's
    Java-8-era grammar, preserving the number of newline characters so AST
    line numbers continue to refer to the original source.

    The original source is never modified for the code chunks returned below.
    """
    output: list[str] = []
    index = 0
    length = len(source)
    state = "normal"

    while index < length:
        if state == "normal":
            if source.startswith("//", index):
                output.append("//")
                index += 2
                state = "line_comment"
                continue

            if source.startswith("/*", index):
                output.append("/*")
                index += 2
                state = "block_comment"
                continue

            if source.startswith('"""', index):
                end = _find_text_block_end(source, index)
                if end is None:
                    # Preserve malformed input so the regular parser reports it.
                    output.append(source[index:])
                    break

                block = source[index:end]
                output.append('"__CODE_RAG_TEXT_BLOCK__"')
                output.append("\n" * block.count("\n"))
                index = end
                continue

            character = source[index]
            output.append(character)
            if character == '"':
                state = "string"
            elif character == "'":
                state = "character"
            index += 1
            continue

        if state == "line_comment":
            character = source[index]
            output.append(character)
            index += 1
            if character == "\n":
                state = "normal"
            continue

        if state == "block_comment":
            if source.startswith("*/", index):
                output.append("*/")
                index += 2
                state = "normal"
            else:
                output.append(source[index])
                index += 1
            continue

        if state in {"string", "character"}:
            character = source[index]
            output.append(character)
            index += 1

            if character == "\\" and index < length:
                output.append(source[index])
                index += 1
            elif state == "string" and character == '"':
                state = "normal"
            elif state == "character" and character == "'":
                state = "normal"

    return "".join(output)


def _find_declaration_end_line(
    source: str,
    start_line: int,
    start_column: int = 1,
) -> int:
    """
    Find a class/method/constructor declaration's last source line.

    Braces and semicolons inside comments, ordinary strings, character
    literals, and Java text blocks are ignored. A declaration with no body
    (for example, an abstract method ending in ``;``) ends at that semicolon.
    """
    if not source:
        return max(1, start_line)

    # Map source line numbers to offsets once for an O(1) starting lookup.
    line_offsets = [0]
    for index, character in enumerate(source):
        if character == "\n":
            line_offsets.append(index + 1)

    start_line = max(1, min(start_line, len(line_offsets)))
    start_column = max(1, start_column)
    index = min(
        line_offsets[start_line - 1] + start_column - 1,
        len(source),
    )
    line_number = start_line
    length = len(source)

    state = "normal"
    body_started = False
    brace_depth = 0

    while index < length:
        character = source[index]
        next_character = source[index + 1] if index + 1 < length else ""

        if state == "normal":
            if character == "/" and next_character == "/":
                state = "line_comment"
                index += 2
                continue

            if character == "/" and next_character == "*":
                state = "block_comment"
                index += 2
                continue

            if source.startswith('"""', index):
                state = "text_block"
                index += 3
                continue

            if character == '"':
                state = "string"
                index += 1
                continue

            if character == "'":
                state = "character"
                index += 1
                continue

            if character == "{":
                if not body_started:
                    body_started = True
                    brace_depth = 1
                else:
                    brace_depth += 1
                index += 1
                continue

            if character == "}" and body_started:
                brace_depth -= 1
                index += 1
                if brace_depth == 0:
                    return line_number
                continue

            if character == ";" and not body_started:
                return line_number

            if character == "\n":
                line_number += 1
            index += 1
            continue

        if state == "line_comment":
            if character == "\n":
                line_number += 1
                state = "normal"
            index += 1
            continue

        if state == "block_comment":
            if character == "*" and next_character == "/":
                state = "normal"
                index += 2
            else:
                if character == "\n":
                    line_number += 1
                index += 1
            continue

        if state in {"string", "character"}:
            closing_quote = '"' if state == "string" else "'"

            if character == "\\" and index + 1 < length:
                if source[index + 1] == "\n":
                    line_number += 1
                index += 2
            elif character == closing_quote:
                state = "normal"
                index += 1
            else:
                if character == "\n":
                    line_number += 1
                index += 1
            continue

        if state == "text_block":
            if source.startswith('"""', index):
                # Backslash escapes are consumed in pairs below, so an escaped
                # delimiter cannot accidentally close the text block.
                state = "normal"
                index += 3
            elif character == "\\" and index + 1 < length:
                if source[index + 1] == "\n":
                    line_number += 1
                index += 2
            else:
                if character == "\n":
                    line_number += 1
                index += 1
            continue

    # Malformed/incomplete declaration: use the final line rather than inventing
    # an earlier boundary. javalang parsing normally rejects such source first.
    return len(source.splitlines()) or 1


def parse_java_file(file_path: str) -> list[dict]:
    """Parse Java source into class/interface, constructor, and method chunks."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".java":
        raise ValueError("The file must be a Java file.")

    source = path.read_text(encoding="utf-8", errors="replace")

    # javalang does not understand Java text blocks. Mask only those literals
    # for AST discovery while retaining all original line breaks.
    ast_source = _mask_text_blocks_for_javalang(source)
    try:
        tree = javalang.parse.parse(ast_source)
    except Exception as exc:
        raise ValueError(f"Could not parse {file_path}: {exc}") from exc

    lines = source.splitlines()
    chunks: list[dict] = []

    def get_code(start_line: int, end_line: int) -> str:
        start = max(start_line - 1, 0)
        end = min(end_line, len(lines))
        return "\n".join(lines[start:end])

    def _expand_start_line(decl_line: int) -> int:
        """Walk upward to include contiguous annotations (single/multi-line) and Javadoc."""
        idx = decl_line - 2  # 0-based index of line immediately above decl_line
        earliest = decl_line
        in_javadoc = False
        paren_depth = 0
        while idx >= 0:
            stripped = lines[idx].strip()
            if in_javadoc:
                earliest = idx + 1
                if stripped.startswith("/**") or stripped.startswith("/*"):
                    in_javadoc = False
                idx -= 1
                continue
            if paren_depth > 0:
                earliest = idx + 1
                paren_depth += stripped.count(")") - stripped.count("(")
                idx -= 1
                continue
            if stripped.startswith("@"):
                earliest = idx + 1
                idx -= 1
                continue
            if stripped.endswith(")") and not stripped.startswith(("}", "{", ";")):
                # Could be the closing line of a multi-line @Annotation(...)
                balance = stripped.count(")") - stripped.count("(")
                if balance > 0:
                    paren_depth = balance
                    earliest = idx + 1
                    idx -= 1
                    continue
            if stripped.endswith("*/"):
                in_javadoc = True
                earliest = idx + 1
                if stripped.startswith("/**") or stripped.startswith("/*"):
                    in_javadoc = False
                idx -= 1
                continue
            break
        return earliest

    def _signature_end_line(start_line: int, max_line: int) -> int:
        """Find the line containing the opening '{' or ';' for a declaration."""
        for ln in range(start_line, min(max_line, len(lines)) + 1):
            text = lines[ln - 1]
            if "{" in text or ";" in text:
                return ln
        return start_line

    def _build_type_skeleton(type_node, start_line: int, end_line: int) -> str:
        """Build a concise Java type skeleton without duplicating method bodies."""
        methods = getattr(type_node, "methods", []) or []
        constructors = getattr(type_node, "constructors", []) or []
        if not methods and not constructors:
            return get_code(start_line, end_line)

        header_end = _signature_end_line(start_line, end_line)
        parts: list[str] = [get_code(start_line, header_end)]

        for field in getattr(type_node, "fields", []) or []:
            pos = get_position(field)
            if not pos:
                continue
            f_start = _expand_start_line(pos[0])
            f_end = _find_declaration_end_line(source, pos[0], pos[1])
            parts.append(get_code(f_start, f_end))

        for member in [*constructors, *methods]:
            pos = get_position(member)
            if not pos:
                continue
            m_start = _expand_start_line(pos[0])
            m_end = _find_declaration_end_line(source, pos[0], pos[1])
            sig_end = _signature_end_line(pos[0], m_end)
            sig = get_code(m_start, sig_end).rstrip()
            if sig.endswith("{"):
                parts.append(f"{sig} ... }}")
            else:
                parts.append(sig)

        parts.append("}")
        return "\n".join(parts)

    def get_position(node) -> tuple[int, int] | None:
        position = getattr(node, "position", None)
        if not position:
            return None
        return (
            max(1, int(getattr(position, "line", 1) or 1)),
            max(1, int(getattr(position, "column", 1) or 1)),
        )

    def add_chunk(
        *,
        node_type: str,
        name: str,
        class_name: str | None,
        parent_class: str | None,
        position: tuple[int, int],
        custom_code: str | None = None,
    ) -> None:
        raw_start, start_column = position
        start_line = _expand_start_line(raw_start)
        end_line = _find_declaration_end_line(source, raw_start, start_column)
        chunks.append(
            {
                "type": node_type,
                "name": name,
                "class_name": class_name,
                "parent_class": parent_class,
                "start_line": start_line,
                "end_line": end_line,
                "code": custom_code if custom_code is not None else get_code(start_line, end_line),
                "file": str(path),
                "language": "java",
            }
        )

    def process_type(type_node, parent_class: str | None = None) -> None:
        class_name = getattr(type_node, "name", None)
        position = get_position(type_node)

        if class_name and position:
            node_kind = type(type_node).__name__
            if node_kind == "ClassDeclaration":
                declaration_type = "class"
            elif node_kind == "InterfaceDeclaration":
                declaration_type = "interface"
            elif node_kind == "EnumDeclaration":
                declaration_type = "enum"
            else:
                declaration_type = "type"

            t_start = _expand_start_line(position[0])
            t_end = _find_declaration_end_line(source, position[0], position[1])
            skeleton = _build_type_skeleton(type_node, t_start, t_end)

            add_chunk(
                node_type=declaration_type,
                name=class_name,
                class_name=class_name,
                parent_class=parent_class,
                position=position,
                custom_code=skeleton,
            )

        for constructor in getattr(type_node, "constructors", []) or []:
            position = get_position(constructor)
            if not position:
                continue
            add_chunk(
                node_type="constructor",
                name=constructor.name,
                class_name=class_name,
                parent_class=class_name,
                position=position,
            )

        for method in getattr(type_node, "methods", []) or []:
            position = get_position(method)
            if not position:
                continue
            add_chunk(
                node_type="method",
                name=method.name,
                class_name=class_name,
                parent_class=class_name,
                position=position,
            )

        for child_type in getattr(type_node, "types", []) or []:
            process_type(child_type, parent_class=class_name)

    for type_node in tree.types:
        process_type(type_node)

    return sorted(
        chunks,
        key=lambda item: (
            item["start_line"],
            item["end_line"],
            item["type"],
            item["name"],
        ),
    )


if __name__ == "__main__":
    print("Java AST Parser")
    print("-" * 30)
    file_path = input("Enter Java file path: ").strip()

    try:
        results = parse_java_file(file_path)
        print(f"\n[SUCCESS] Found {len(results)} code elements.\n")

        for item in results:
            owner = (
                f"{item['class_name']}."
                if item["class_name"]
                and item["type"] in {"method", "constructor"}
                else ""
            )
            print(
                f"{item['type'].upper():12} {owner}{item['name']:35} "
                f"lines {item['start_line']}-{item['end_line']}"
            )
    except Exception as exc:
        print(f"[ERROR] {exc}")

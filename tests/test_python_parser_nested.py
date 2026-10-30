from parsing.python_parser import parse_python_file


def test_class_method_local_function_is_not_misclassified_as_method(tmp_path):
    source = '''\
class Example:
    def method(self):
        def local_helper(value):
            return value + 1
        return local_helper(2)
'''
    file_path = tmp_path / "nested_class_function.py"
    file_path.write_text(source, encoding="utf-8")

    chunks = parse_python_file(str(file_path))
    by_name = {(chunk["name"], chunk["start_line"]): chunk for chunk in chunks}

    cls = next(c for c in chunks if c["type"] == "class" and c["name"] == "Example")
    method = next(c for c in chunks if c["name"] == "method")
    nested = next(c for c in chunks if c["name"] == "local_helper")

    assert cls["class_name"] == "Example"
    assert method["type"] == "method"
    assert method["class_name"] == "Example"
    assert nested["type"] == "function"
    assert nested["class_name"] is None
    assert nested["parent_function"] == "method"
    assert nested["start_line"] == 3
    assert nested["end_line"] == 4
    assert "def local_helper(value):" in nested["code"]
    assert "return value + 1" in nested["code"]


def test_module_function_local_function_stays_module_function(tmp_path):
    source = '''\
def outer(value):
    def inner(item):
        return item * 2
    return inner(value)
'''
    file_path = tmp_path / "nested_module_function.py"
    file_path.write_text(source, encoding="utf-8")

    chunks = parse_python_file(str(file_path))
    outer = next(c for c in chunks if c["name"] == "outer")
    inner = next(c for c in chunks if c["name"] == "inner")

    assert outer["type"] == "function"
    assert outer["class_name"] is None
    assert inner["type"] == "function"
    assert inner["class_name"] is None
    assert inner["parent_function"] == "outer"
    assert inner["start_line"] == 2
    assert inner["end_line"] == 3
    assert "return item * 2" in inner["code"]


def test_nested_class_method_keeps_its_direct_class_owner(tmp_path):
    source = '''\
def outer():
    class Inner:
        def method(self):
            return 1
'''
    file_path = tmp_path / "class_inside_function.py"
    file_path.write_text(source, encoding="utf-8")

    chunks = parse_python_file(str(file_path))
    inner_class = next(c for c in chunks if c["type"] == "class")
    method = next(c for c in chunks if c["name"] == "method")

    assert inner_class["name"] == "Inner"
    assert inner_class["parent_function"] == "outer"
    assert method["type"] == "method"
    assert method["class_name"] == "Inner"

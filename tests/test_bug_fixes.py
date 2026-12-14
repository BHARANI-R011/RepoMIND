"""Regression tests for edge-case bug fixes across parsers and config."""

from pathlib import Path
import sys
from types import SimpleNamespace

from llm.config_manager import ConfigManager, LLMConfig
from parsing.java_parser import parse_java_file
from parsing.python_parser import parse_python_file


def test_python_one_liner_method_skeleton_does_not_leak_body(tmp_path: Path):
    source = (
        "class Mini:\n"
        "    def get_secret(self): return 'secret_val'\n"
        "    def multi(self):\n"
        "        return 2\n"
    )
    py_file = tmp_path / "mini.py"
    py_file.write_text(source, encoding="utf-8")

    chunks = parse_python_file(str(py_file))
    cls_chunk = next(c for c in chunks if c["type"] == "class")
    assert "def get_secret(self): ..." in cls_chunk["code"]
    assert "secret_val" not in cls_chunk["code"]


def test_java_multiline_annotation_included_in_method_chunk(tmp_path: Path):
    source = (
        "public class DemoController {\n"
        "    @RequestMapping(\n"
        "        value = \"/demo\",\n"
        "        method = RequestMethod.GET\n"
        "    )\n"
        "    public String index() {\n"
        "        return \"ok\";\n"
        "    }\n"
        "}\n"
    )
    java_file = tmp_path / "DemoController.java"
    java_file.write_text(source, encoding="utf-8")

    chunks = parse_java_file(str(java_file))
    method = next(c for c in chunks if c["type"] == "method" and c["name"] == "index")
    assert method["start_line"] == 2
    assert "@RequestMapping(" in method["code"]


def test_keyring_ref_does_not_silently_fallback_to_env_key(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLAMA_API_KEY", "stale_env_key")
    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_password=lambda svc, acct: None),
    )

    cfg_mgr = ConfigManager(
        config_path=tmp_path / ".coderag" / "config.json",
        env_path=tmp_path / ".env",
    )
    cfg = LLMConfig(provider_type="cloud", credential_ref="keyring:coderag/cloud_openai")
    assert cfg_mgr.resolve_api_key(cfg) == ""


from pathlib import Path

from app.analysis.symbol_extractor import extract_symbols
from app.analysis.symbol_index import SymbolIndex, build_symbol_index
from app.analysis.call_graph import CallGraph


def test_symbol_lookup_finds_names_in_natural_language_questions() -> None:
    symbols = [
        {
            "symbol_id": "dispatch-id",
            "symbol_name": "full_dispatch_request",
            "qualified_name": "src.flask.app.Flask.full_dispatch_request",
            "symbol_type": "instance_method",
            "file_path": "src/flask/app.py",
            "module_name": "src.flask.app",
            "start_line": 992,
            "end_line": 1019,
            "associated_chunk_ids": ["chunk_565"],
        },
        {
            "symbol_id": "dispatch-other-id",
            "symbol_name": "full_dispatch_request",
            "qualified_name": "other.app.Flask.full_dispatch_request",
            "symbol_type": "instance_method",
            "file_path": "other/app.py",
            "module_name": "other.app",
            "start_line": 10,
            "end_line": 20,
            "associated_chunk_ids": ["chunk_9"],
        },
    ]
    index = SymbolIndex("test", symbols)

    matches = index.lookup(
        "What processing happens in full_dispatch_request?"
    )

    assert {match["symbol_id"] for match in matches} == {
        "dispatch-id",
        "dispatch-other-id",
    }
    assert {
        match["symbol_id"]
        for match in index.lookup("Inspect Flask.full_dispatch_request now")
    } == {
        "dispatch-id",
        "dispatch-other-id",
    }
    assert index.lookup("full_dispatch_request")[0]["symbol_id"] == "dispatch-id"


def test_symbol_lookup_uses_boundaries_and_preserves_direct_lookup() -> None:
    symbols = [
        {
            "symbol_id": "app-id",
            "symbol_name": "app",
            "qualified_name": "pkg.app",
            "symbol_type": "function",
            "file_path": "pkg/app.py",
            "module_name": "pkg",
            "start_line": 1,
            "end_line": 2,
            "associated_chunk_ids": ["chunk_1"],
        },
    ]
    index = SymbolIndex("test", symbols)

    assert index.lookup("pkg.app") == symbols
    assert index.lookup("How does application startup work?") == []
    assert index.lookup("How does app startup work?") == []
    assert index.lookup("Update the `app` function") == symbols
    assert index.lookup("Call app() here") == symbols


def test_symbol_extraction_distinguishes_nested_calls(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "pkg" / "module.py"
    source.parent.mkdir()
    source.write_text(
        """
import os

class Base:
    pass

class Example(Base):
    def outer(self):
        def inner():
            return os.path.join("a", "b")
        return inner()

    @staticmethod
    def utility(x: int) -> str:
        return str(x)
""".lstrip(),
        encoding="utf-8",
    )

    chunks = [
        {
            "chunk_id": "chunk_0",
            "metadata": {
                "file_path": "pkg/module.py",
                "start_line": 7,
                "end_line": 12,
            },
        }
    ]

    symbols = extract_symbols(repo, "ExampleRepo", [source], chunks)
    index = SymbolIndex("ExampleRepo", symbols)

    outer = index.qualified_lookup("pkg.module.Example.outer")
    inner = index.qualified_lookup("pkg.module.Example.outer.inner")

    assert len(outer) == 1
    assert len(inner) == 1
    assert outer[0]["outgoing_calls"] == ["inner()"]
    assert inner[0]["outgoing_calls"] == ["os.path.join('a', 'b')"]
    assert outer[0]["associated_chunk_ids"] == ["chunk_0"]
    assert inner[0]["associated_chunk_ids"] == ["chunk_0"]

    example = index.qualified_lookup("pkg.module.Example")
    assert len(example) == 1
    assert example[0]["inheritance"] == ["Base"]
    assert index.methods_for_class("pkg.module.Example")


def test_symbol_index_persists_and_loads(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "service.py"
    source.write_text("def dispatch_request(request):\n    return request\n", encoding="utf-8")

    index = build_symbol_index(
        repo,
        "service",
        [source],
        commit_hash="abc123",
    )
    loaded = SymbolIndex.load("service")

    assert loaded is not None
    assert loaded.qualified_lookup("service.dispatch_request")
    assert index.partial_lookup("DISPATCH")


def test_call_graph_resolves_callers_and_callees(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "api.py"
    source.write_text(
        """
def start():
    return finish()

def finish():
    return 1
""".lstrip(),
        encoding="utf-8",
    )

    symbols = __import__(
        "app.analysis.symbol_extractor",
        fromlist=["extract_symbols"],
    ).extract_symbols(repo, "api", [source])
    graph = CallGraph("api", symbols).build()
    index = SymbolIndex("api", symbols)

    start = index.qualified_lookup("api.start")[0]
    finish = index.qualified_lookup("api.finish")[0]
    assert graph.callees(start["symbol_id"])[0]["symbol_id"] == finish["symbol_id"]
    assert graph.callers(finish["symbol_id"])[0]["symbol_id"] == start["symbol_id"]


def test_module_level_code_does_not_request_docstring(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "entry.py"
    source.write_text(
        'print("module startup")\nVALUE = 1\n',
        encoding="utf-8",
    )

    symbols = extract_symbols(repo, "entry", [source])
    module_symbols = [
        symbol for symbol in symbols
        if symbol["symbol_type"] == "module_level"
    ]

    assert len(module_symbols) == 1
    assert module_symbols[0]["docstring"] == ""
    assert module_symbols[0]["outgoing_calls"] == ["print('module startup')"]

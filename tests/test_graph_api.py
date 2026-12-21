from app import main as api
from app.analysis.call_graph import CallGraph
from app.analysis.repository_index import save_registry
from app.analysis.symbol_index import SymbolIndex


def test_repository_list_excludes_deleted_checkout(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    canonical = {"name": "sample", "repository_id": "sample-id"}
    legacy = {"name": "legacy", "repository_id": "legacy-id"}
    deleted = {"name": "deleted", "repository_id": "deleted-id"}
    save_registry({"repositories": [canonical, legacy, deleted]})
    data_dir = tmp_path / "data"
    (data_dir / "sample-id").mkdir()
    (data_dir / "legacy").mkdir()
    (data_dir / ".indices" / "deleted-id").mkdir()

    assert api.repositories() == {"repositories": [canonical, legacy]}


def test_graph_endpoint_returns_ids_matching_edge_endpoints(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    symbols = [
        {
            "symbol_id": "start-id",
            "symbol_name": "start",
            "qualified_name": "pkg.start",
            "symbol_type": "function",
            "file_path": "pkg.py",
            "module_name": "pkg",
            "start_line": 1,
            "end_line": 2,
            "outgoing_calls": ["finish()"],
            "associated_chunk_ids": [],
        },
        {
            "symbol_id": "finish-id",
            "symbol_name": "finish",
            "qualified_name": "pkg.finish",
            "symbol_type": "function",
            "file_path": "pkg.py",
            "module_name": "pkg",
            "start_line": 4,
            "end_line": 5,
            "outgoing_calls": [],
            "associated_chunk_ids": [],
        },
    ]
    built_graph = CallGraph("sample", symbols).build()
    built_graph.save()
    loaded_graph = CallGraph.load("sample")
    assert loaded_graph is not None
    assert "symbol_id" not in loaded_graph.graph.nodes["start-id"]

    monkeypatch.setattr(
        api,
        "_structural_indexes",
        lambda repository: (SymbolIndex("sample", symbols), loaded_graph),
    )

    response = api.graph("sample", "pkg.start", 1)

    node_ids = {node["symbol_id"] for node in response["nodes"]}
    assert response["selected_symbol_id"] == "start-id"
    assert node_ids == {"start-id", "finish-id"}
    assert len(response["edges"]) == 1
    assert response["edges"][0]["source"] in node_ids
    assert response["edges"][0]["target"] in node_ids


def test_repository_status_prefers_active_indexing_job(
    monkeypatch,
) -> None:
    active_status = {
        "status": "completed",
        "repository": "sample",
        "result": {"structural_complete": True},
    }
    monkeypatch.setattr(api, "index_status", {"sample": active_status})
    monkeypatch.setattr(
        api,
        "resolve_repository",
        lambda repository: {
            "name": repository,
            "repository_id": "sample-id",
        },
    )

    assert api.repository_status("sample") == active_status


def test_repository_status_marks_registered_repository_complete(
    monkeypatch,
) -> None:
    monkeypatch.setattr(api, "index_status", {})
    monkeypatch.setattr(
        api,
        "resolve_repository",
        lambda repository: {
            "name": repository,
            "repository_id": "sample-id",
        },
    )

    response = api.repository_status("sample")

    assert response["status"] == "completed"
    assert response["repository_id"] == "sample-id"

from app.analysis.call_graph import CallGraph
from app.analysis.symbol_index import SymbolIndex
from app.retrieval.graph_retrieval import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
import app.retrieval.hybrid as hybrid_module


class FakeSemanticRetriever:
    def __init__(self, repo_id):
        self.repo_id = repo_id

    def retrieve(self, question, top_k=5):
        return [{
            "chunk_id": "chunk_shared",
            "code": "shared",
            "metadata": {
                "file_path": "src/example.py",
                "start_line": 10,
                "end_line": 12,
                "name": "Example.run",
                "subchunk_index": 0,
            },
        }]


class FakeKeywordRetriever:
    def __init__(self, documents):
        self.documents = documents

    def retrieve(self, query, top_k=5):
        return [{
            "chunk_id": "chunk_shared",
            "code": "shared",
            "metadata": {
                "file_path": "src/example.py",
                "start_line": 10,
                "end_line": 12,
                "name": "Example.run",
                "subchunk_index": 0,
            },
        }]


class FakeRankedRetriever:
    def __init__(self, results):
        self.results = results

    def retrieve(self, query, top_k=5):
        return self.results[:top_k]


def test_hybrid_deduplicates_shared_chunk_and_expands_candidate_pool(monkeypatch):
    monkeypatch.setattr(hybrid_module, "CodeRetriever", FakeSemanticRetriever)
    monkeypatch.setattr(hybrid_module, "BM25Retriever", FakeKeywordRetriever)
    retriever = HybridRetriever(
        "repo",
        symbol_index=None,
        chunks=[{
            "chunk_id": "chunk_shared",
            "code": "shared",
            "metadata": {
                "file_path": "src/example.py",
                "start_line": 10,
                "end_line": 12,
                "name": "Example.run",
                "subchunk_index": 0,
            },
        }],
    )

    results = retriever.retrieve("How does Example.run work?", top_k=5)

    assert len(results) == 1
    assert results[0]["retrieval_sources"] == ["keyword", "semantic"]
    assert results[0]["rrf_score"] == 2.0 / 61.0


def test_hybrid_keeps_distinct_subchunks_separate():
    from app.retrieval.chunk_identity import chunk_identity

    first = {
        "code": "first",
        "metadata": {
            "file_path": "src/example.py",
            "start_line": 10,
            "end_line": 20,
            "name": "Example.run",
            "subchunk_index": 0,
        },
    }
    second = {
        "code": "second",
        "metadata": {
            "file_path": "src/example.py",
            "start_line": 10,
            "end_line": 20,
            "name": "Example.run",
            "subchunk_index": 1,
        },
    }

    assert chunk_identity(first) != chunk_identity(second)


def test_graph_expanded_candidate_can_reach_final_selection():
    wsgi = {
        "chunk_id": "chunk_wsgi",
        "code": "def wsgi_app(): pass",
        "metadata": {
            "file_path": "src/flask/app.py",
            "start_line": 1566,
            "end_line": 1616,
            "name": "Flask.wsgi_app",
        },
    }
    dispatch = {
        "chunk_id": "chunk_dispatch",
        "code": "def full_dispatch_request(): pass",
        "metadata": {
            "file_path": "src/flask/app.py",
            "start_line": 992,
            "end_line": 1019,
            "name": "Flask.full_dispatch_request",
        },
        "rrf_score": 0.01,
    }
    symbols = [
        {
            "symbol_id": "wsgi-id",
            "symbol_name": "wsgi_app",
            "qualified_name": "src.flask.app.Flask.wsgi_app",
            "symbol_type": "instance_method",
            "file_path": "src/flask/app.py",
            "module_name": "src.flask.app",
            "start_line": 1566,
            "end_line": 1616,
            "associated_chunk_ids": ["chunk_wsgi"],
            "outgoing_calls": ["self.full_dispatch_request(ctx)"],
        },
        {
            "symbol_id": "dispatch-id",
            "symbol_name": "full_dispatch_request",
            "qualified_name": "src.flask.app.Flask.full_dispatch_request",
            "symbol_type": "instance_method",
            "file_path": "src/flask/app.py",
            "module_name": "src.flask.app",
            "start_line": 992,
            "end_line": 1019,
            "associated_chunk_ids": ["chunk_dispatch"],
            "outgoing_calls": [],
        },
    ]
    index = SymbolIndex("flask", symbols)
    graph = CallGraph("flask", symbols).build()

    class FakeHybrid:
        def __init__(self):
            self.chunks = [wsgi, dispatch]
            self.keyword = FakeRankedRetriever([dict(dispatch, score=1.0)])

        def retrieve(self, question, top_k=5):
            return [dict(wsgi, rrf_score=0.02)]

    retriever = GraphRetriever(
        "flask",
        FakeHybrid(),
        index,
        graph,
        max_context_chars=12000,
        reserve_graph_slots=1,
    )

    selected = retriever.retrieve(
        "What processing happens in full_dispatch_request?",
        top_k=5,
        depth=1,
    )

    assert len(selected) == 2
    assert selected[-1]["chunk_id"] == "chunk_dispatch"
    assert selected[-1]["graph_expanded"] is True
    assert selected[-1]["graph_keyword_score"] == 1.0


def test_graph_retriever_does_not_reserve_unmatched_graph_neighbor():
    wsgi = {
        "chunk_id": "chunk_wsgi",
        "code": "def wsgi_app(): pass",
        "metadata": {
            "file_path": "src/flask/app.py",
            "start_line": 1,
            "end_line": 2,
            "name": "Flask.wsgi_app",
        },
    }
    neighbor = {
        "chunk_id": "chunk_unrelated",
        "code": "def update_blog(): pass",
        "metadata": {
            "file_path": "src/flask/blog.py",
            "start_line": 10,
            "end_line": 12,
            "name": "update_blog",
        },
    }
    symbols = [
        {
            "symbol_id": "wsgi-id",
            "symbol_name": "wsgi_app",
            "qualified_name": "src.flask.app.Flask.wsgi_app",
            "symbol_type": "instance_method",
            "file_path": "src/flask/app.py",
            "module_name": "src.flask.app",
            "start_line": 1,
            "end_line": 2,
            "associated_chunk_ids": ["chunk_wsgi"],
            "outgoing_calls": ["update_blog()"],
        },
        {
            "symbol_id": "update-id",
            "symbol_name": "update_blog",
            "qualified_name": "src.flask.blog.update_blog",
            "symbol_type": "function",
            "file_path": "src/flask/blog.py",
            "module_name": "src.flask.blog",
            "start_line": 10,
            "end_line": 12,
            "associated_chunk_ids": ["chunk_unrelated"],
            "outgoing_calls": [],
        },
    ]
    index = SymbolIndex("flask", symbols)
    graph = CallGraph("flask", symbols).build()

    class FakeHybrid:
        chunks = [wsgi, neighbor]
        keyword = FakeRankedRetriever([])

        def retrieve(self, question, top_k=5):
            return [dict(wsgi, rrf_score=0.02)]

    selected = GraphRetriever(
        "flask",
        FakeHybrid(),
        index,
        graph,
        reserve_graph_slots=1,
    ).retrieve("Explain wsgi_app()", top_k=1, depth=1)

    assert [chunk["chunk_id"] for chunk in selected] == ["chunk_wsgi"]
    assert not selected[0].get("graph_expanded")
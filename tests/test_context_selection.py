import pytest

from app.retrieval.context_selection import select_context
from app import main as api
from app.generation import answer as answer_module
from app.main import select_context as app_select_context
from evaluation.run_evaluation import _context_limited


def _chunk(chunk_id: str, code: str, graph_expanded: bool = False) -> dict:
    return {
        "chunk_id": chunk_id,
        "code": code,
        "metadata": {
            "file_path": f"src/{chunk_id}.py",
            "start_line": 1,
            "end_line": len(code.splitlines()),
            "name": chunk_id,
        },
        "graph_expanded": graph_expanded,
    }


def test_context_selection_skips_oversized_first_chunk_and_respects_limits():
    chunks = [
        _chunk("large", "x" * 11),
        _chunk("small-1", "abc"),
        _chunk("small-2", "defg"),
        _chunk("small-3", "h"),
    ]

    selected = select_context(chunks, top_k=2, max_context_chars=5)

    assert [chunk["chunk_id"] for chunk in selected] == ["small-1", "small-3"]
    assert sum(len(chunk["code"]) for chunk in selected) <= 5
    assert all(chunk["code"] != "x" * 11 for chunk in selected)

    metadata_heavy = _chunk("metadata-heavy", "code")
    metadata_heavy["metadata"]["docstring"] = "x" * 100
    assert select_context(
        [metadata_heavy],
        top_k=1,
        max_context_chars=4,
    ) == [metadata_heavy]


def test_app_and_evaluation_use_the_shared_selection_policy():
    chunks = [
        _chunk("too-large", "x" * 12001),
        _chunk("later-fit", "source"),
    ]

    expected = select_context(chunks, top_k=5, max_context_chars=12000)
    assert app_select_context(chunks, top_k=5, max_context_chars=12000) == expected
    assert _context_limited(chunks) == expected
    assert [chunk["chunk_id"] for chunk in expected] == ["later-fit"]


def test_graph_reservation_falls_back_when_candidate_exceeds_budget():
    chunks = [
        _chunk("hybrid-1", "12345"),
        _chunk("hybrid-2", "67890"),
        _chunk("graph-too-large", "abcdefghijk", graph_expanded=True),
    ]

    selected = select_context(
        chunks,
        top_k=2,
        max_context_chars=10,
        reserve_graph_slots=1,
    )

    assert [chunk["chunk_id"] for chunk in selected] == [
        "hybrid-1",
        "hybrid-2",
    ]


def test_graph_candidate_uses_reserved_slot_when_it_fits():
    chunks = [
        _chunk("hybrid-1", "12345"),
        _chunk("hybrid-2", "67890"),
        _chunk("graph", "abcde", graph_expanded=True),
    ]

    selected = select_context(
        chunks,
        top_k=2,
        max_context_chars=10,
        reserve_graph_slots=1,
    )

    assert [chunk["chunk_id"] for chunk in selected] == [
        "hybrid-1",
        "graph",
    ]
    assert selected[-1]["graph_expanded"] is True


def test_api_preserves_success_shape_and_uses_shared_selection(monkeypatch):
    oversized = _chunk("oversized", "x" * 10)
    fitting = _chunk("fitting", "code")
    answer_chunks = []

    class FakeVectorStore:
        def __init__(self, repository_id):
            pass

        def migrate_from(self, repository):
            return False

    class FakeCodeRetriever:
        def __init__(self, repository_id):
            pass

        def retrieve(self, question, top_k):
            assert top_k == 20
            return [oversized, fitting]

    monkeypatch.setattr(
        api,
        "_repository_record",
        lambda repository: {
            "name": repository,
            "repository_id": "repo-id",
        },
    )
    monkeypatch.setattr(api, "CodeVectorStore", FakeVectorStore)
    monkeypatch.setattr(api, "CodeRetriever", FakeCodeRetriever)
    monkeypatch.setattr(
        answer_module,
        "resolve_retrieval_query",
        lambda question, history: {
            "rewritten_query": question,
            "needs_clarification": False,
            "clarification": "",
        },
    )

    def generate_answer(question, chunks, history):
        answer_chunks.extend(chunks)
        return "answer"

    monkeypatch.setattr(answer_module, "generate_answer", generate_answer)

    result = api.ask_repository(
        "repo",
        api.AskRequest(
            question="question",
            mode="vector",
            top_k=1,
            context_limit=5,
        ),
    )

    assert set(result) == {
        "answer",
        "retrieved_chunks",
        "mode",
        "conversation_id",
    }
    assert result["answer"] == "answer"
    assert [chunk["chunk_id"] for chunk in answer_chunks] == ["fitting"]


def test_api_surfaces_generation_failure_as_gateway_error(monkeypatch):
    class FakeVectorStore:
        def __init__(self, repository_id):
            pass

        def migrate_from(self, repository):
            return False

    class FakeCodeRetriever:
        def __init__(self, repository_id):
            pass

        def retrieve(self, question, top_k):
            return [_chunk("fit", "code")]

    monkeypatch.setattr(
        api,
        "_repository_record",
        lambda repository: {
            "name": repository,
            "repository_id": "repo-id",
        },
    )
    monkeypatch.setattr(api, "CodeVectorStore", FakeVectorStore)
    monkeypatch.setattr(api, "CodeRetriever", FakeCodeRetriever)
    monkeypatch.setattr(
        answer_module,
        "resolve_retrieval_query",
        lambda question, history: {
            "rewritten_query": question,
            "needs_clarification": False,
            "clarification": "",
        },
    )
    monkeypatch.setattr(
        answer_module,
        "generate_answer",
        lambda *args: (_ for _ in ()).throw(
            answer_module.AnswerGenerationError(
                "Answer model returned an empty response."
            )
        ),
    )

    with pytest.raises(api.HTTPException) as error:
        api.ask_repository(
            "repo",
            api.AskRequest(question="question"),
        )

    assert error.value.status_code == 502
    assert "empty response" in error.value.detail


def test_api_keeps_all_existing_retrieval_modes_valid():
    for mode in ("vector", "hybrid", "graph"):
        assert api.AskRequest(question="q", mode=mode).mode == mode

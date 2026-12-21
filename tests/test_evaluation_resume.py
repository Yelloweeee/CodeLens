from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.run_evaluation import (
    _aggregate,
    _is_quota_exhausted,
    _pending_generation_operations,
    _pending_judge_operations,
    _restore_retrieved_chunks,
    _record_generation_failure,
    _validate_judge_model,
    judge_answer,
)


def test_restore_retrieved_chunks_matches_saved_metadata():
    indexed = [{
        "chunk_id": "chunk_4",
        "code": "def f(): return 1",
        "metadata": {
            "file_path": "src/example.py",
            "name": "Example.f",
            "start_line": 10,
            "end_line": 11,
        },
    }]
    saved = [{
        "metadata": {
            "file_path": "src/example.py",
            "name": "Example.f",
            "start_line": 10,
            "end_line": 11,
        },
        "graph_expanded": True,
    }]

    restored = _restore_retrieved_chunks("repo-id", saved, indexed)

    assert len(restored) == 1
    assert restored[0]["code"] == indexed[0]["code"]
    assert restored[0]["graph_expanded"] is True


def test_restore_retrieved_chunks_fails_if_saved_context_is_unavailable():
    with pytest.raises(ValueError, match="without rerunning retrieval"):
        _restore_retrieved_chunks(
            "repo-id",
            [{"metadata": {"file_path": "missing.py", "start_line": 1, "end_line": 2}}],
            [],
        )


def test_quota_detection_recognizes_http_429():
    class RateLimitedError(Exception):
        status_code = 429

    assert _is_quota_exhausted(RateLimitedError("daily free limit"))


def test_resumed_generation_without_full_timing_is_excluded_from_average():
    records = [{
        "approaches": {
            "vector": {
                "status": "completed",
                "precision_at_5": 0.2,
                "recall_at_5": 0.5,
                "response_time_seconds": None,
                "answer_correctness": None,
            },
            "hybrid": {
                "status": "retrieval_only",
                "precision_at_5": 0.2,
                "recall_at_5": 0.5,
                "response_time_seconds": None,
                "answer_correctness": None,
            },
            "graph": {
                "status": "retrieval_only",
                "precision_at_5": 0.2,
                "recall_at_5": 0.5,
                "response_time_seconds": None,
                "answer_correctness": None,
            },
        },
    }]

    vector = _aggregate(records)[0]

    assert vector["completed"] == 1
    assert vector["response_time_count"] == 0
    assert vector["average_response_time_seconds"] is None


def test_judge_requires_a_distinct_free_model():
    _validate_judge_model("provider/judge:free", "provider/generator:free")
    with pytest.raises(ValueError, match="free OpenRouter model"):
        _validate_judge_model("provider/judge", "provider/generator:free")
    with pytest.raises(ValueError, match="differ"):
        _validate_judge_model("provider/model:free", "provider/model:free")


def test_resume_candidates_do_not_repeat_completed_empty_generation():
    record = {
        "question_id": "Q-1",
        "approaches": {
            "vector": {
                "status": "completed",
                "answer": "",
                "answer_correctness": None,
            },
            "hybrid": {
                "status": "retrieval_only",
                "answer": None,
                "answer_correctness": None,
            },
            "graph": {
                "status": "failed",
                "answer": None,
                "answer_correctness": None,
            },
        },
    }
    results = {"questions": [record]}

    assert [mode for _, mode, _ in _pending_generation_operations(results)] == [
        "hybrid",
        "graph",
    ]
    assert [mode for _, mode, _ in _pending_judge_operations(results)] == ["vector"]


def test_generation_failure_is_recorded_separately_from_retrieval():
    row = {
        "status": "retrieval_only",
        "generation_status": "not_started",
        "generation_error": None,
        "error": None,
    }

    error = _record_generation_failure(
        row,
        RuntimeError("Answer model response was truncated (finish_reason=length)."),
    )

    assert row["status"] == "failed"
    assert row["generation_status"] == "failed"
    assert row["generation_error"] == error
    assert "finish_reason=length" in row["error"]


def test_judge_requests_json_and_validates_the_returned_justification():
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content='{"score": 4, "justification": "Supported by source."}'
            )
        )]
    )

    judged = judge_answer(client, "provider/judge:free", "question", "answer", "reference", "source")

    assert judged == {"score": 4, "justification": "Supported by source."}
    assert client.chat.completions.create.call_args.kwargs["response_format"] == {
        "type": "json_object"
    }

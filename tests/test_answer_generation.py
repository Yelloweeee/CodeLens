from types import SimpleNamespace

import pytest

from app.generation import answer as answer_module


def _response(content: str | None, finish_reason: str | None = "stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]
    )


def _empty_choices_response():
    return SimpleNamespace(choices=[])


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.responses)


def _install_client(monkeypatch, *responses):
    completions = FakeCompletions(responses)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=completions,
        )
    )
    monkeypatch.setattr(answer_module, "_client", lambda: client)
    return completions


def test_generate_answer_returns_successful_content(monkeypatch):
    completions = _install_client(monkeypatch, _response(" grounded answer "))

    answer = answer_module.generate_answer(
        "What does this do?",
        [{"code": "def f(): pass", "metadata": {}}],
    )

    assert answer == " grounded answer "
    assert [call["max_tokens"] for call in completions.calls] == [1500]


@pytest.mark.parametrize("content", [None, "", "   "])
def test_generate_answer_rejects_empty_response(monkeypatch, content):
    completions = _install_client(monkeypatch, _response(content))

    with pytest.raises(
        answer_module.AnswerGenerationError,
        match="empty response",
    ):
        answer_module.generate_answer(
            "What does this do?",
            [{"code": "def f(): pass", "metadata": {}}],
        )

    assert len(completions.calls) == 1


def test_generate_answer_rejects_missing_response_choices(monkeypatch):
    completions = _install_client(monkeypatch, _empty_choices_response())

    with pytest.raises(
        answer_module.AnswerGenerationError,
        match="no response choices",
    ):
        answer_module.generate_answer(
            "What does this do?",
            [{"code": "def f(): pass", "metadata": {}}],
        )

    assert len(completions.calls) == 1


@pytest.mark.parametrize("partial_answer", [None, "partial answer"])
def test_generate_answer_retries_with_a_larger_budget(monkeypatch, partial_answer):
    completions = _install_client(
        monkeypatch,
        _response(partial_answer, "length"),
        _response("complete answer"),
    )

    assert answer_module.generate_answer(
        "What does this do?",
        [{"code": "def f(): pass", "metadata": {}}],
    ) == "complete answer"

    assert [call["max_tokens"] for call in completions.calls] == [1500, 4096]
    assert completions.calls[0]["messages"] == completions.calls[1]["messages"]


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_generate_answer_rejects_truncated_retry(monkeypatch, finish_reason):
    completions = _install_client(
        monkeypatch,
        _response("partial answer", finish_reason),
        _response("another partial answer", finish_reason),
    )

    with pytest.raises(
        answer_module.AnswerGenerationError,
        match=f"output limit twice.*{finish_reason}",
    ):
        answer_module.generate_answer(
            "What does this do?",
            [{"code": "def f(): pass", "metadata": {}}],
        )

    assert len(completions.calls) == 2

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
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return self.response


def _install_client(monkeypatch, response):
    completions = FakeCompletions(response)
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=completions,
        )
    )
    monkeypatch.setattr(answer_module, "_client", lambda: client)
    return completions


def test_generate_answer_returns_successful_content(monkeypatch):
    _install_client(monkeypatch, _response(" grounded answer "))

    answer = answer_module.generate_answer(
        "What does this do?",
        [{"code": "def f(): pass", "metadata": {}}],
    )

    assert answer == " grounded answer "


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

    assert completions.calls == 1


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

    assert completions.calls == 1


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens"])
def test_generate_answer_rejects_truncated_response(monkeypatch, finish_reason):
    completions = _install_client(
        monkeypatch,
        _response("partial answer", finish_reason),
    )

    with pytest.raises(
        answer_module.AnswerGenerationError,
        match=f"truncated.*{finish_reason}",
    ):
        answer_module.generate_answer(
            "What does this do?",
            [{"code": "def f(): pass", "metadata": {}}],
        )

    assert completions.calls == 1

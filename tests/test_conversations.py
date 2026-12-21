from types import SimpleNamespace

import pytest

from app.conversations import (
    append_turn,
    create_conversation,
    delete_conversation,
    list_conversations,
    load_conversation,
    recent_history,
    rename_conversation,
)


def test_conversation_crud_and_history(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    conversation = create_conversation("repo-id", "New conversation")
    conversation_id = conversation["conversation_id"]

    assert list_conversations("repo-id")[0]["conversation_id"] == conversation_id
    assert load_conversation("repo-id", conversation_id) is not None

    append_turn(
        "repo-id",
        conversation_id,
        "What does dispatch_request do?",
        "It prepares and dispatches the request.",
        [{"metadata": {"file_path": "src/app.py", "start_line": 1, "end_line": 2}}],
    )
    loaded = load_conversation("repo-id", conversation_id)
    assert loaded["title"] == "What does dispatch_request do?"
    assert len(loaded["messages"]) == 2
    assert recent_history(loaded)[0]["role"] == "user"

    renamed = rename_conversation("repo-id", conversation_id, "Request handling")
    assert renamed["title"] == "Request handling"
    assert delete_conversation("repo-id", conversation_id) is True
    assert load_conversation("repo-id", conversation_id) is None


def test_conversation_isolation(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    first = create_conversation("repo-one")
    second = create_conversation("repo-two")

    assert list_conversations("repo-one")[0]["conversation_id"] == first["conversation_id"]
    assert list_conversations("repo-two")[0]["conversation_id"] == second["conversation_id"]
    assert load_conversation("repo-one", second["conversation_id"]) is None


def test_resolve_reference_uses_conversation_history(monkeypatch) -> None:
    from app.generation.answer import resolve_retrieval_query

    class Choices:
        message = type(
            "Message",
            (),
            {"content": '```json\n{"standalone_query":"Which imports are used in app/core/scraper.py?","needs_clarification":false,"clarification":""}\n```'},
        )()

    class Completions:
        def create(self, **kwargs):
            return type("Response", (), {"choices": [Choices()]})()

    client = type(
        "Client",
        (),
        {"chat": type("Chat", (), {"completions": Completions()})()},
    )()
    monkeypatch.setattr("app.generation.answer._client", lambda: client)

    history = [
        {"role": "user", "content": "Explain scraper.py."},
        {"role": "assistant", "content": "scraper.py is app/core/scraper.py and handles scraping."},
    ]
    result = resolve_retrieval_query(
        "Which imports are used in this?",
        history,
    )
    assert result["needs_clarification"] is False
    assert "app/core/scraper.py" in result["rewritten_query"]


def test_ambiguous_reference_requests_clarification(monkeypatch) -> None:
    from app.generation.answer import resolve_retrieval_query

    class Choices:
        message = type(
            "Message",
            (),
            {"content": '{"standalone_query":"","needs_clarification":true,"clarification":"Which file do you mean?"}'},
        )()

    class Completions:
        def create(self, **kwargs):
            return type("Response", (), {"choices": [Choices()]})()

    client = type(
        "Client",
        (),
        {"chat": type("Chat", (), {"completions": Completions()})()},
    )()
    monkeypatch.setattr("app.generation.answer._client", lambda: client)

    result = resolve_retrieval_query(
        "Which imports are used in that?",
        [
            {"role": "user", "content": "Explain scraper.py"},
            {"role": "assistant", "content": "It also mentions parser.py but not clearly."},
        ],
    )
    assert result["needs_clarification"] is True
    assert result["clarification"]


def test_standalone_question_is_not_rewritten() -> None:
    from app.generation.answer import resolve_retrieval_query

    result = resolve_retrieval_query(
        "Explain app/core/scraper.py",
        [{"role": "user", "content": "What is parser.py?"}],
    )
    assert result["rewritten_query"] == "Explain app/core/scraper.py"
    assert result["needs_clarification"] is False


@pytest.mark.parametrize(
    "question",
    [
        "How is this repository structured?",
        "Explain this repo's layout.",
        "What are the main components of this codebase?",
        "How does this project handle requests?",
    ],
)
@pytest.mark.parametrize("history", [[], [{"role": "user", "content": "Explain app.py."}]])
def test_current_repository_reference_is_standalone(question, history, monkeypatch) -> None:
    from app.generation.answer import resolve_retrieval_query

    def unexpected_client():
        pytest.fail("A standalone repository question should skip the query rewrite.")

    monkeypatch.setattr("app.generation.answer._client", unexpected_client)
    assert resolve_retrieval_query(question, history) == {
        "rewritten_query": question,
        "needs_clarification": False,
        "clarification": "",
    }


@pytest.mark.parametrize(
    "question",
    [
        "What does this function do?",
        "Where in this repository is this function defined?",
    ],
)
def test_unresolved_this_still_requires_clarification(question) -> None:
    from app.generation.answer import resolve_retrieval_query

    assert resolve_retrieval_query(question, [])["needs_clarification"] is True


@pytest.mark.parametrize(
    "rewrite_response, expected_query",
    [
        (None, "what is the most important part of this repository"),
        ("", "what is the most important part of this repository"),
        (
            '{"needs_clarification":true,"clarification":"Which file do you mean?"}',
            "what is the most important part of this repository",
        ),
        (
            '{"standalone_query":"What is the most important part of app.py?"}',
            "What is the most important part of app.py?",
        ),
    ],
)
def test_bare_this_in_overview_uses_repository_when_needed(
    rewrite_response, expected_query, monkeypatch
) -> None:
    from app.generation.answer import resolve_retrieval_query

    def create(**kwargs):
        if rewrite_response is None:
            raise RuntimeError("Query rewrite failed")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=rewrite_response))]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("app.generation.answer._client", lambda: client)
    history = [{"role": "user", "content": "Explain the core components."}]
    question = "what is the most important part of this"

    assert resolve_retrieval_query(question, [])["rewritten_query"] == (
        "what is the most important part of this repository"
    )
    assert resolve_retrieval_query(question, history) == {
        "rewritten_query": expected_query,
        "needs_clarification": False,
        "clarification": "",
    }


@pytest.mark.parametrize(
    "question, expected_context",
    [
        ("what does that mean", "Recent code references: scrape_dynamic, app/core/scraper.py, scrape_static"),
        ("explain the second scraping function", "Referenced symbol: scrape_dynamic"),
    ],
)
def test_follow_up_query_recovers_context_when_rewrite_fails(
    question, expected_context, monkeypatch
) -> None:
    from app.generation.answer import resolve_retrieval_query

    def create(**kwargs):
        assert kwargs["max_tokens"] > 120
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("app.generation.answer._client", lambda: client)
    history = [
        {"role": "user", "content": "Explain the two scraping methods."},
        {
            "role": "assistant",
            "content": (
                "## 1. Static (`scrape_static`)\n\n1. Call `requests.get`.\n"
                "2. Read `response.text`.\n\n## 2. Dynamic (`scrape_dynamic`)"
            ),
        },
        {"role": "user", "content": "Suggest an improvement."},
        {
            "role": "assistant",
            "content": "Improve `scrape_dynamic` in `app/core/scraper.py`. A second option is `scrape_static`.",
        },
        {"role": "user", "content": "What does that mean?"},
        {"role": "assistant", "content": "Could you identify which file, function or class your reference is pointing to?"},
    ]

    assert resolve_retrieval_query(question, history) == {
        "rewritten_query": f"{question}\n{expected_context}",
        "needs_clarification": False,
        "clarification": "",
    }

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
            {"content": '{"standalone_query":"Which imports are used in app/core/scraper.py?","needs_clarification":false,"clarification":""}'},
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

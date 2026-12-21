import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


CONVERSATIONS_ROOT = Path("data") / ".conversations"
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock(key: str) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


def validate_identifier(value: str, label: str = "identifier") -> str:
    value = str(value).strip()
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {label}.")
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def conversation_directory(repository_id: str) -> Path:
    repository_id = validate_identifier(repository_id, "repository ID")
    return CONVERSATIONS_ROOT / repository_id


def conversation_path(repository_id: str, conversation_id: str) -> Path:
    conversation_id = validate_identifier(conversation_id, "conversation ID")
    return conversation_directory(repository_id) / f"{conversation_id}.json"


def create_conversation(repository_id: str, title: str | None = None) -> dict:
    repository_id = validate_identifier(repository_id, "repository ID")
    conversation_id = str(uuid.uuid4())
    now = utc_now()
    conversation = {
        "conversation_id": conversation_id,
        "repository_id": repository_id,
        "title": str(title or "New conversation").strip() or "New conversation",
        "messages": [],
        "created_at": now,
        "updated_at": now,
    }
    with _lock(conversation_id):
        save_conversation(conversation)
    return conversation


def save_conversation(conversation: dict) -> dict:
    repository_id = validate_identifier(
        conversation["repository_id"], "repository ID"
    )
    conversation_id = validate_identifier(
        conversation["conversation_id"], "conversation ID"
    )
    conversation["repository_id"] = repository_id
    conversation["conversation_id"] = conversation_id
    conversation["updated_at"] = utc_now()

    directory = conversation_directory(repository_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{conversation_id}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(conversation, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)
    return conversation


def load_conversation(
    repository_id: str,
    conversation_id: str,
) -> dict | None:
    repository_id = validate_identifier(repository_id, "repository ID")
    conversation_id = validate_identifier(conversation_id, "conversation ID")
    path = conversation_path(repository_id, conversation_id)
    if not path.exists():
        return None
    try:
        with _lock(conversation_id):
            conversation = json.loads(path.read_text(encoding="utf-8"))
        if conversation.get("repository_id") != repository_id:
            return None
        if conversation.get("conversation_id") != conversation_id:
            return None
        if not isinstance(conversation.get("messages"), list):
            conversation["messages"] = []
        return conversation
    except (json.JSONDecodeError, OSError):
        return None


def list_conversations(repository_id: str) -> list[dict]:
    repository_id = validate_identifier(repository_id, "repository ID")
    directory = conversation_directory(repository_id)
    if not directory.exists():
        return []
    conversations = []
    for path in directory.glob("*.json"):
        try:
            conversation = json.loads(path.read_text(encoding="utf-8"))
            if (
                conversation.get("repository_id") == repository_id
                and isinstance(conversation.get("messages"), list)
            ):
                conversations.append(conversation)
        except (json.JSONDecodeError, OSError):
            continue
    conversations.sort(
        key=lambda item: item.get("updated_at", ""),
        reverse=True,
    )
    return conversations


def rename_conversation(
    repository_id: str,
    conversation_id: str,
    title: str,
) -> dict | None:
    title = str(title).strip()
    if not title:
        raise ValueError("Conversation title cannot be empty.")
    conversation_id = validate_identifier(conversation_id, "conversation ID")
    conversation = load_conversation(repository_id, conversation_id)
    if conversation is None:
        return None
    with _lock(conversation_id):
        conversation["title"] = title
        return save_conversation(conversation)


def delete_conversation(repository_id: str, conversation_id: str) -> bool:
    repository_id = validate_identifier(repository_id, "repository ID")
    conversation_id = validate_identifier(conversation_id, "conversation ID")
    path = conversation_path(repository_id, conversation_id)
    if not path.exists():
        return False
    conversation = load_conversation(repository_id, conversation_id)
    if conversation is None:
        return False
    with _lock(conversation_id):
        path.unlink()
    return True


def append_turn(
    repository_id: str,
    conversation_id: str,
    question: str,
    answer: str,
    sources: list[dict],
) -> dict | None:
    conversation_id = validate_identifier(conversation_id, "conversation ID")
    conversation = load_conversation(repository_id, conversation_id)
    if conversation is None:
        return None
    with _lock(conversation_id):
        now = utc_now()
        conversation["messages"].append({
            "role": "user",
            "content": question,
            "timestamp": now,
        })
        conversation["messages"].append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "timestamp": now,
        })
        if len(conversation["messages"]) == 2:
            conversation["title"] = title_from_question(question)
        return save_conversation(conversation)


def title_from_question(question: str, max_length: int = 48) -> str:
    title = " ".join(str(question).strip().split())
    if len(title) <= max_length:
        return title or "New conversation"
    return title[: max_length - 1].rstrip() + "…"


def recent_history(conversation: dict | None, message_limit: int = 12) -> list[dict]:
    if not conversation:
        return []
    messages = conversation.get("messages", [])
    if not isinstance(messages, list):
        return []
    history = []
    for message in messages[-max(1, message_limit):]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            history.append({
                "role": role,
                "content": content,
            })
    return history

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from git import Repo


REGISTRY_PATH = Path("data") / ".indices" / "repositories.json"


def repository_name_from_url(repo_url: str) -> str:
    parsed = urlparse(repo_url.rstrip("/"))
    name = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return name.removesuffix(".git")


def canonical_repository_id(repo_url: str) -> str:
    parsed = urlparse(repo_url.rstrip("/").lower())
    path = parsed.path.strip("/").removesuffix(".git")
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
    name = repository_name_from_url(repo_url)
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in name
    )
    return f"{safe_name}-{digest}"


def git_commit_hash(repo_path: Path) -> str:
    try:
        return Repo(repo_path).head.commit.hexsha
    except Exception:
        return ""


def load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        return {"repositories": []}
    try:
        payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(payload.get("repositories"), list):
            return payload
    except (json.JSONDecodeError, OSError):
        pass
    return {"repositories": []}


def save_registry(payload: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = REGISTRY_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    temporary.replace(REGISTRY_PATH)


def resolve_repository(repo_name: str) -> dict | None:
    normalized = repo_name.lower()
    matches = [
        item for item in load_registry()["repositories"]
        if item["name"].lower() == normalized
        or item["repository_id"].lower() == normalized
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def resolve_repository_matches(repo_name: str) -> list[dict]:
    normalized = repo_name.lower()
    return [
        item for item in load_registry()["repositories"]
        if item["name"].lower() == normalized
        or item["repository_id"].lower() == normalized
    ]


def structural_is_stale(repository_id: str, repo_path: Path) -> bool:
    record = next(
        (
            item for item in load_registry()["repositories"]
            if item["repository_id"] == repository_id
        ),
        None,
    )
    if not record:
        return False
    if not record.get("structural_complete"):
        return True
    current_commit = git_commit_hash(repo_path)
    return bool(
        current_commit
        and record.get("git_commit_hash")
        and current_commit != record["git_commit_hash"]
    )


def update_repository_manifest(
    repository_url: str,
    repo_name: str,
    repository_id: str,
    commit_hash: str,
    python_files: int,
    chunks: int,
    symbols: int,
    graph_nodes: int,
    resolved_edges: int,
    unresolved_calls: int,
    structural_complete: bool,
    structural_error: str = "",
) -> dict:
    registry = load_registry()
    records = registry["repositories"]
    record = next(
        (item for item in records if item["repository_id"] == repository_id),
        None,
    )
    new_record = {
        "repository_url": repository_url,
        "name": repo_name,
        "repository_id": repository_id,
        "git_commit_hash": commit_hash,
        "indexing_timestamp": datetime.now(timezone.utc).isoformat(),
        "structural_schema_version": 1,
        "structural_complete": structural_complete,
        "structural_error": structural_error,
        "python_files": python_files,
        "code_chunks": chunks,
        "symbols": symbols,
        "graph_nodes": graph_nodes,
        "resolved_edges": resolved_edges,
        "unresolved_calls": unresolved_calls,
    }
    if record:
        record.clear()
        record.update(new_record)
    else:
        records.append(new_record)
    save_registry(registry)
    return new_record

import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.analysis.call_graph import CallGraph
from app.analysis.repository_analyzer import analyze_repository
from app.analysis.repository_index import (
    load_registry,
    resolve_repository,
)
from app.analysis.symbol_index import SymbolIndex
from app.indexing.vector_store import CodeVectorStore
from app.ingestion.index_repository import index_repository
from app.retrieval.graph_retrieval import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.context_selection import select_context
from app.retrieval.search import CodeRetriever


app = FastAPI(title="CodeLens Codebase Intelligence")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

index_status: dict[str, dict] = {}


class IndexRequest(BaseModel):
    repository_url: str


class AskRequest(BaseModel):
    question: str
    mode: Literal["vector", "hybrid", "graph"] = "vector"
    top_k: int = Field(default=5, ge=1)
    depth: int = Field(default=2, ge=1)
    context_limit: int = Field(default=12000, ge=1)
    conversation_id: str | None = None


class ConversationCreateRequest(BaseModel):
    title: str | None = None


class ConversationRenameRequest(BaseModel):
    title: str


def _repository_record(repository: str) -> dict:
    from app.analysis.repository_index import resolve_repository_matches
    matches = resolve_repository_matches(repository)
    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Repository name '{repository}' is ambiguous.",
                "candidates": [
                    item["repository_id"] for item in matches
                ],
            },
        )
    record = resolve_repository(repository)
    if record:
        return record
    repo_path = Path("data") / repository
    if not repo_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Repository '{repository}' is not indexed.",
        )
    return {
        "name": repository,
        "repository_id": repository,
        "repository_url": "",
    }


def _structural_indexes(repository: str) -> tuple[SymbolIndex, CallGraph | None]:
    record = resolve_repository(repository)
    structural_id = record["repository_id"] if record else repository
    from app.analysis.repository_index import structural_is_stale
    repo_path = Path("data") / structural_id
    if not repo_path.exists():
        repo_path = Path("data") / repository
    if structural_is_stale(structural_id, repo_path):
        raise HTTPException(
            status_code=409,
            detail=f"Structural indexes are stale for '{repository}'.",
        )
    symbol_index = SymbolIndex.load(structural_id) or SymbolIndex.load(repository)
    call_graph = CallGraph.load(structural_id) or CallGraph.load(repository)
    if symbol_index is None:
        raise HTTPException(
            status_code=404,
            detail=f"Structural indexes are missing for '{repository}'.",
        )
    return symbol_index, call_graph


def _single_symbol(symbol_index: SymbolIndex, query: str) -> dict:
    matches = symbol_index.lookup(query)
    if not matches:
        raise HTTPException(
            status_code=404,
            detail=f"Symbol '{query}' cannot be found.",
        )
    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Symbol '{query}' is ambiguous.",
                "candidates": [
                    match["qualified_name"] for match in matches
                ],
            },
        )
    return matches[0]


def _with_source(repository: str, symbol: dict) -> dict:
    result = dict(symbol)
    record = resolve_repository(repository)
    structural_id = record["repository_id"] if record else repository
    repo_path = (Path("data") / structural_id).resolve()
    if not repo_path.exists():
        repo_path = (Path("data") / repository).resolve()
    source_path = (repo_path / symbol["file_path"]).resolve()
    if repo_path not in source_path.parents:
        result["source"] = ""
        return result
    if not source_path.exists():
        result["source"] = ""
        return result
    try:
        lines = source_path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError):
        result["source"] = ""
        return result
    start = max(symbol["start_line"] - 1, 0)
    end = min(symbol["end_line"], len(lines))
    result["source"] = "\n".join(lines[start:end])
    return result


def _index_worker(repository_url: str, status_key: str) -> None:
    try:
        index_status[status_key].update({"status": "cloning"})
        result = index_repository(repository_url)
        index_status[status_key].update({
            "status": "completed",
            "result": result,
        })
    except Exception as exc:
        index_status[status_key].update({
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        })


@app.get("/")
def root() -> dict:
    return {"service": "CodeLens", "status": "running"}


@app.post("/repositories/index")
def index_repository_endpoint(request: IndexRequest) -> dict:
    from app.analysis.repository_index import (
        canonical_repository_id,
        repository_name_from_url,
    )

    name = repository_name_from_url(request.repository_url)
    repository_id = canonical_repository_id(request.repository_url)
    status_key = repository_id
    index_status[status_key] = {
        "status": "starting",
        "repository": name,
        "repository_id": repository_id,
        "result": None,
        "error": None,
    }
    thread = threading.Thread(
        target=_index_worker,
        args=(request.repository_url, status_key),
        daemon=True,
    )
    thread.start()
    return {
        "repository": name,
        "repository_id": repository_id,
        "status": "starting",
    }


@app.get("/repositories")
def repositories() -> dict:
    data_dir = Path("data")
    records = load_registry()["repositories"]
    return {
        "repositories": [
            record for record in records
            if (data_dir / record["repository_id"]).is_dir()
            or (data_dir / record["name"]).is_dir()
        ],
    }


@app.post("/repositories/{repository}/conversations")
def create_repository_conversation(
    repository: str,
    request: ConversationCreateRequest,
) -> dict:
    record = _repository_record(repository)
    from app.conversations import create_conversation
    conversation = create_conversation(
        record["repository_id"],
        request.title,
    )
    return {"conversation": conversation}


@app.get("/repositories/{repository}/conversations")
def repository_conversations(repository: str) -> dict:
    record = _repository_record(repository)
    from app.conversations import list_conversations
    return {
        "conversations": list_conversations(record["repository_id"])
    }


@app.get("/repositories/{repository}/conversations/{conversation_id}")
def get_repository_conversation(
    repository: str,
    conversation_id: str,
) -> dict:
    record = _repository_record(repository)
    from app.conversations import load_conversation
    conversation = load_conversation(
        record["repository_id"],
        conversation_id,
    )
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation was not found.",
        )
    return {"conversation": conversation}


@app.patch("/repositories/{repository}/conversations/{conversation_id}")
def rename_repository_conversation(
    repository: str,
    conversation_id: str,
    request: ConversationRenameRequest,
) -> dict:
    record = _repository_record(repository)
    from app.conversations import rename_conversation
    try:
        conversation = rename_conversation(
            record["repository_id"],
            conversation_id,
            request.title,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation was not found.",
        )
    return {"conversation": conversation}


@app.delete("/repositories/{repository}/conversations/{conversation_id}")
def delete_repository_conversation(
    repository: str,
    conversation_id: str,
) -> dict:
    record = _repository_record(repository)
    from app.conversations import delete_conversation
    deleted = delete_conversation(record["repository_id"], conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Conversation was not found.",
        )
    return {"deleted": True}


@app.get("/repositories/{repository}/status")
def repository_status(repository: str) -> dict:
    record = resolve_repository(repository)
    status_key = record["repository_id"] if record else repository
    job_status = index_status.get(status_key)
    if not job_status:
        job_status = index_status.get(repository)
    if not job_status:
        job_status = next(
            (
                status
                for status in index_status.values()
                if status.get("repository") == repository
                or status.get("repository_id") == repository
            ),
            None,
        )
    if job_status:
        return job_status

    record = resolve_repository(repository)
    if record:
        return {
            **record,
            "status": "completed",
        }
    repo_path = Path("data") / status_key
    if not repo_path.exists():
        repo_path = Path("data") / repository
    if repo_path.exists():
        return {
            "name": repository,
            "repository_id": repository,
            "structural_complete": False,
        }
    raise HTTPException(status_code=404, detail="Repository is not indexed.")


@app.post("/repositories/{repository}/ask")
def ask_repository(repository: str, request: AskRequest) -> dict:
    record = _repository_record(repository)
    repository_id = record["repository_id"]
    CodeVectorStore(repository_id).migrate_from(record["name"])
    conversation = None
    conversation_history = []
    if request.conversation_id:
        from app.conversations import (
            load_conversation,
            recent_history,
            validate_identifier,
        )
        try:
            conversation_id = validate_identifier(
                request.conversation_id,
                "conversation ID",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        conversation = load_conversation(repository_id, conversation_id)
        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation was not found for this repository.",
            )
        conversation_history = recent_history(conversation)

    print(
        "[CodeLens] conversation_id="
        f"{conversation['conversation_id'] if conversation else '(standalone)'} "
        f"history_messages={len(conversation_history)} "
        f"original_question={request.question!r}"
    )

    from app.generation.answer import resolve_retrieval_query
    resolution = resolve_retrieval_query(
        request.question,
        conversation_history,
    )
    retrieval_question = resolution["rewritten_query"] or request.question
    print(
        "[CodeLens] rewritten_question="
        f"{retrieval_question!r}"
    )

    if resolution["needs_clarification"]:
        clarification = resolution["clarification"]
        if conversation is not None:
            from app.conversations import append_turn
            conversation = append_turn(
                repository_id,
                conversation["conversation_id"],
                request.question,
                clarification,
                [],
            )
        print("[CodeLens] clarification_required=true")
        return {
            "answer": clarification,
            "retrieved_chunks": [],
            "mode": request.mode,
            "conversation_id": (
                conversation["conversation_id"] if conversation else None
            ),
            "needs_clarification": True,
        }

    if request.mode == "vector":
        chunks = CodeRetriever(repository_id).retrieve(
            retrieval_question,
            top_k=max(request.top_k, 20),
        )
    else:
        symbol_index, call_graph = _structural_indexes(repository)
        chunks = CodeVectorStore(repository_id).get_chunks()
        hybrid = HybridRetriever(
            repository_id,
            symbol_index,
            chunks,
        )
        if request.mode == "hybrid":
            retrieved = hybrid.retrieve(
                retrieval_question,
                top_k=max(request.top_k, 20),
            )
        else:
            if call_graph is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Call graph is missing for '{repository}'.",
                )
            retriever = GraphRetriever(
                repository,
                hybrid,
                symbol_index,
                call_graph,
                max_context_chars=request.context_limit,
            )
            retrieved = retriever.retrieve(
                retrieval_question,
                top_k=request.top_k,
                depth=request.depth,
            )
        chunks = retrieved
    chunks = select_context(
        chunks,
        top_k=request.top_k,
        max_context_chars=request.context_limit,
        reserve_graph_slots=1 if request.mode == "graph" else 0,
    )

    retrieved_files = sorted({
        str(
            (chunk.get("metadata") or chunk).get("file_path", "")
        )
        for chunk in chunks
        if str((chunk.get("metadata") or chunk).get("file_path", ""))
    })
    retrieved_symbols = sorted({
        str(
            (chunk.get("metadata") or chunk).get(
                "qualified_name",
                (chunk.get("metadata") or chunk).get("name", ""),
            )
        )
        for chunk in chunks
        if str(
            (chunk.get("metadata") or chunk).get(
                "qualified_name",
                (chunk.get("metadata") or chunk).get("name", ""),
            )
        )
    })
    print(
        "[CodeLens] retrieved_files="
        f"{retrieved_files} retrieved_symbols={retrieved_symbols}"
    )

    from app.generation.answer import (
        AnswerGenerationError,
        generate_answer,
    )

    try:
        answer = generate_answer(
            request.question,
            chunks,
            conversation_history,
        )
    except AnswerGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if conversation is not None:
        from app.conversations import append_turn
        conversation = append_turn(
            repository_id,
            conversation["conversation_id"],
            request.question,
            answer,
            chunks,
        )
    return {
        "answer": answer,
        "retrieved_chunks": chunks,
        "mode": request.mode,
        "conversation_id": (
            conversation["conversation_id"] if conversation else None
        ),
    }


@app.get("/repositories/{repository}/symbols")
def symbols(
    repository: str,
    query: str | None = Query(default=None),
) -> dict:
    symbol_index, _ = _structural_indexes(repository)
    matches = (
        symbol_index.lookup(query)
        if query
        else symbol_index.symbols
    )
    return {"symbols": matches}


@app.get("/repositories/{repository}/callers")
def callers(repository: str, symbol: str = Query(...)) -> dict:
    symbol_index, call_graph = _structural_indexes(repository)
    if call_graph is None:
        raise HTTPException(status_code=404, detail="Call graph is missing.")
    target = _single_symbol(symbol_index, symbol)
    matches = call_graph.callers(target["symbol_id"])
    return {
        "target": _with_source(repository, target),
        "callers": [
            _with_source(repository, match) for match in matches
        ],
    }


@app.get("/repositories/{repository}/callees")
def callees(repository: str, symbol: str = Query(...)) -> dict:
    symbol_index, call_graph = _structural_indexes(repository)
    if call_graph is None:
        raise HTTPException(status_code=404, detail="Call graph is missing.")
    target = _single_symbol(symbol_index, symbol)
    matches = call_graph.callees(target["symbol_id"])
    return {
        "target": _with_source(repository, target),
        "callees": [
            _with_source(repository, match) for match in matches
        ],
    }


@app.get("/repositories/{repository}/impact")
def impact(
    repository: str,
    symbol: str = Query(...),
    depth: int = Query(default=3, ge=1),
) -> dict:
    symbol_index, call_graph = _structural_indexes(repository)
    if call_graph is None:
        raise HTTPException(status_code=404, detail="Call graph is missing.")
    target = _single_symbol(symbol_index, symbol)
    matches = call_graph.impact(target["symbol_id"], depth)
    return {
        "target": _with_source(repository, target),
        "affected": [
            _with_source(repository, match) for match in matches
        ],
    }


@app.get("/repositories/{repository}/graph")
def graph(
    repository: str,
    symbol: str | None = Query(default=None),
    depth: int = Query(default=2, ge=1),
) -> dict:
    symbol_index, call_graph = _structural_indexes(repository)
    if call_graph is None:
        raise HTTPException(status_code=404, detail="Call graph is missing.")
    selected_symbol_id = None
    if symbol:
        target = _single_symbol(symbol_index, symbol)
        selected_symbol_id = target["symbol_id"]
        node_ids = {target["symbol_id"]}
        frontier = set(node_ids)
        for _ in range(depth):
            next_frontier = set()
            for node_id in frontier:
                next_frontier.update(call_graph.graph.successors(node_id))
                next_frontier.update(call_graph.graph.predecessors(node_id))
            node_ids.update(next_frontier)
            frontier = next_frontier
        nodes = [
            {
                **dict(call_graph.graph.nodes[node_id]),
                "symbol_id": node_id,
            }
            for node_id in node_ids
        ]
        edges = [
            {
                "source": source,
                "target": target_id,
                **dict(data),
            }
            for source, target_id, data in call_graph.graph.edges(data=True)
            if source in node_ids and target_id in node_ids
        ]
    else:
        nodes = [
            {
                **dict(data),
                "symbol_id": node_id,
            }
            for node_id, data in call_graph.graph.nodes(data=True)
        ]
        edges = [
            {
                "source": source,
                "target": target_id,
                **dict(data),
            }
            for source, target_id, data in call_graph.graph.edges(data=True)
        ]
    return {
        "nodes": nodes,
        "edges": edges,
        "selected_symbol_id": selected_symbol_id,
    }


@app.get("/repositories/{repository}/path")
def potential_path(
    repository: str,
    start: str = Query(...),
    end: str = Query(...),
) -> dict:
    symbol_index, call_graph = _structural_indexes(repository)
    if call_graph is None:
        raise HTTPException(status_code=404, detail="Call graph is missing.")
    start_symbol = _single_symbol(symbol_index, start)
    end_symbol = _single_symbol(symbol_index, end)
    path = call_graph.path(
        start_symbol["symbol_id"],
        end_symbol["symbol_id"],
    )
    if path is None:
        raise HTTPException(
            status_code=404,
            detail="No call graph path exists between the symbols.",
        )
    return {"path": [_with_source(repository, item) for item in path]}

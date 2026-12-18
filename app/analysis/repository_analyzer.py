from pathlib import Path

from app.analysis.call_graph import CallGraph
from app.analysis.repository_index import (
    canonical_repository_id,
    git_commit_hash,
    update_repository_manifest,
)
from app.analysis.symbol_index import build_symbol_index, symbol_index_dir
from app.indexing.vector_store import CodeVectorStore
from app.ingestion.file_filter import get_python_files
from app.retrieval.bm25 import BM25Retriever


def analyze_repository(
    repo_url: str,
    repo_name: str,
    repo_path: Path,
) -> dict:
    python_files = get_python_files(repo_path)
    repository_id = canonical_repository_id(repo_url)
    chunks = CodeVectorStore(repository_id).get_chunks()
    commit_hash = git_commit_hash(repo_path)

    result = {
        "repository": repo_name,
        "repository_id": repository_id,
        "files_found": len(python_files),
        "chunks_created": len(chunks),
        "symbols": 0,
        "graph_nodes": 0,
        "resolved_edges": 0,
        "unresolved_calls": 0,
        "structural_complete": False,
        "structural_error": "",
    }

    try:
        symbol_index = build_symbol_index(
            repo_path,
            repository_id,
            python_files,
            chunks,
            commit_hash,
        )

        BM25Retriever(chunks).save(
            symbol_index_dir(repository_id) / "bm25.json"
        )

        graph = CallGraph(repository_id, symbol_index.symbols).build()
        graph.save()

        result.update({
            "symbols": len(symbol_index.symbols),
            "graph_nodes": graph.graph.number_of_nodes(),
            "resolved_edges": graph.graph.number_of_edges(),
            "unresolved_calls": len(graph.unresolved_calls),
            "structural_complete": True,
        })
    except Exception as exc:
        result["structural_error"] = f"{type(exc).__name__}: {exc}"

    update_repository_manifest(
        repository_url=repo_url,
        repo_name=repo_name,
        repository_id=repository_id,
        commit_hash=commit_hash,
        python_files=result["files_found"],
        chunks=result["chunks_created"],
        symbols=result["symbols"],
        graph_nodes=result["graph_nodes"],
        resolved_edges=result["resolved_edges"],
        unresolved_calls=result["unresolved_calls"],
        structural_complete=result["structural_complete"],
        structural_error=result["structural_error"],
    )
    return result

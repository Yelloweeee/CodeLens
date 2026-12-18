
from pathlib import Path
import threading

from app.ingestion.clone_repo import clone_repository
from app.ingestion.file_filter import get_python_files
from app.ingestion.parser import parse_python_file
from app.indexing.embeddings import EmbeddingGenerator
from app.indexing.vector_store import CodeVectorStore
from app.analysis.repository_analyzer import analyze_repository
from app.analysis.repository_index import (
    canonical_repository_id,
    repository_name_from_url,
)


_INDEX_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def _index_lock(repository_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        return _INDEX_LOCKS.setdefault(repository_id, threading.RLock())


def embed_in_batches(
    generator,
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:

    embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        batch_embeddings = generator.embed_documents(batch)

        embeddings.extend(batch_embeddings)

    return embeddings


def index_repository(repo_url: str) -> dict:
    """
    Clone a repository, extract code chunks,
    generate embeddings, and store them in ChromaDB.
    """
    repository_id = canonical_repository_id(repo_url)
    repo_name = repository_name_from_url(repo_url)

    with _index_lock(repository_id):
        try:
            repo_path = clone_repository(repo_url)
        except FileExistsError:
            repo_path = Path("data") / repository_id

        repo_path = Path(repo_path)
        if not repo_path.exists():
            raise ValueError(
                f"Repository checkout missing after cloning: {repo_path}"
            )

        python_files = get_python_files(repo_path)
        all_chunks = []
        for file_path in python_files:
            all_chunks.extend(parse_python_file(file_path, repo_path))

        if not all_chunks:
            vector_store = CodeVectorStore(repository_id)
            vector_store.collection.delete()
            structural = analyze_repository(
                repo_url=repo_url,
                repo_name=repo_name,
                repo_path=repo_path,
            )
            return {
                "repository": repo_name,
                "repository_id": repository_id,
                "files_found": len(python_files),
                "chunks_created": 0,
                "message": "No supported code chunks found.",
                "structural_complete": structural["structural_complete"],
            }

        print(f"Found {len(python_files)} Python files.")
        print(f"Created {len(all_chunks)} code chunks.")

        texts = [chunk["embedding_text"] for chunk in all_chunks]
        embedding_generator = EmbeddingGenerator()
        embeddings = embed_in_batches(
            generator=embedding_generator,
            texts=texts,
            batch_size=32,
        )
        print(f"Generated embeddings for {len(embeddings)} chunks.")

        vector_store = CodeVectorStore(repository_id)
        vector_store.add_chunks(all_chunks, embeddings, replace=True)

        print("Building structural indexes...")
        structural = analyze_repository(
            repo_url=repo_url,
            repo_name=repo_name,
            repo_path=repo_path,
        )

        result = {
            "repository": repo_name,
            "repository_id": repository_id,
            "files_found": len(python_files),
            "chunks_created": len(all_chunks),
            "message": "Repository indexed successfully.",
            "structural_complete": structural["structural_complete"],
            "symbols": structural["symbols"],
            "graph_nodes": structural["graph_nodes"],
            "resolved_edges": structural["resolved_edges"],
            "unresolved_calls": structural["unresolved_calls"],
            "structural_error": structural["structural_error"],
        }
        if not structural["structural_complete"]:
            result["message"] = (
                "Repository vector index created successfully, "
                "but structural analysis failed."
            )
        return result


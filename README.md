# CodeLens

CodeLens is a Python codebase Q&A system that combines existing AST chunking,
Jina embeddings, ChromaDB semantic retrieval, BM25 lexical retrieval, symbol
metadata, and a static Python call graph.

The original vector-only pipeline remains the default. Phase 2 features are
additive and do not regenerate embeddings when structural indexes are built.

## Requirements

- Python 3.13+
- `uv`
- Jina API key
- OpenRouter API key
- Node.js 18+ for the React dependency explorer

Create a `.env` file in the project root:

```text
JINA_API_KEY=...
OPENROUTER_API_KEY=...
```

## Install

```powershell
uv sync
```

## FastAPI

Start the backend:

```powershell
uv run uvicorn app.main:app --reload
```

API documentation is available at `http://localhost:8000/docs`.

## React dependency explorer

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` to index a repository, ask questions about its
code, and explore its dependency graph.

## Structural index files

Structural metadata is stored under `data/.indices/`. Indexed source is in
`data/`, and vector embeddings remain in `chroma_db/`. None of these generated
directories should be committed.

If structural analysis fails, the existing vector index remains usable.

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

## CLI

Index a repository:

```powershell
uv run python -m app.cli index https://github.com/pallets/flask
```

Ask using vector, hybrid, or graph-aware retrieval:

```powershell
uv run python -m app.cli ask flask "How does Flask handle requests?" --mode vector
uv run python -m app.cli ask flask "How does Flask handle requests?" --mode hybrid
uv run python -m app.cli ask flask "How does Flask handle requests?" --mode graph --depth 2
```

Demo on a previously unseen repository:

```powershell
uv run python -m app.cli demo https://github.com/pallets/flask "How does Flask handle requests?" --mode graph
```

Upgrade an existing repository index without regenerating embeddings:

```powershell
uv run python -m app.cli analyze flask
uv run python -m app.cli analyze flask --rebuild
```

Symbol and graph commands:

```powershell
uv run python -m app.cli symbol flask "Flask.dispatch_request"
uv run python -m app.cli callers flask "Flask.dispatch_request"
uv run python -m app.cli callees flask "Flask.wsgi_app"
uv run python -m app.cli impact flask "Flask.dispatch_request" --depth 3
uv run python -m app.cli path flask "Flask.wsgi_app" "Flask.dispatch_request"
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

Open `http://localhost:5173`.

## Structural index files

Structural metadata is stored under `data/.indices/`. Indexed source is in
`data/`, and vector embeddings remain in `chroma_db/`. None of these generated
directories should be committed.

Structural analysis may fail independently; the existing vector index remains
usable. Re-run `analyze` to rebuild symbols and graph metadata after an index
failure or source revision change.
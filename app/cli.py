"""Command-line entry points for the codebase Q&A pipeline."""

import argparse
import os
from collections.abc import Sequence

from dotenv import load_dotenv


def _add_question_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("repository", help="Indexed repository name")
    command.add_argument("question", help="Question to ask about the code")
    command.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of code chunks to retrieve (default: 5)",
    )
    command.add_argument(
        "--mode",
        choices=["vector", "hybrid", "graph"],
        default="vector",
        help="Retrieval mode (default: vector)",
    )
    command.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Graph traversal depth (default: 2)",
    )
    command.add_argument(
        "--context-limit",
        type=int,
        default=12000,
        help="Maximum graph context characters (default: 12000)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Index a Python repository and ask questions about its code."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index_command = commands.add_parser(
        "index",
        help="Clone and index a Git repository",
    )
    index_command.add_argument("repository_url", help="Git repository URL")

    ask_command = commands.add_parser(
        "ask",
        help="Ask a question about an indexed repository",
    )
    _add_question_arguments(ask_command)

    demo_command = commands.add_parser(
        "demo",
        help="Run the full index, retrieve, and answer pipeline",
    )
    demo_command.add_argument("repository_url", help="Git repository URL")
    demo_command.add_argument("question", help="Question to ask about the code")
    demo_command.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of code chunks to retrieve (default: 5)",
    )
    demo_command.add_argument(
        "--mode",
        choices=["vector", "hybrid", "graph"],
        default="vector",
        help="Retrieval mode (default: vector)",
    )
    demo_command.add_argument(
        "--depth",
        type=int,
        default=2,
        help="Graph traversal depth (default: 2)",
    )
    demo_command.add_argument(
        "--context-limit",
        type=int,
        default=12000,
        help="Maximum graph context characters (default: 12000)",
    )

    analyze_command = commands.add_parser(
        "analyze",
        help="Build structural indexes for an existing repository",
    )
    analyze_command.add_argument("repository", help="Indexed repository name")
    analyze_command.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild structural indexes without regenerating embeddings",
    )

    symbol_command = commands.add_parser("symbol", help="Look up a symbol")
    symbol_command.add_argument("repository", help="Indexed repository name")
    symbol_command.add_argument("symbol", help="Symbol name or qualified name")

    callers_command = commands.add_parser("callers", help="Find direct callers")
    callers_command.add_argument("repository", help="Indexed repository name")
    callers_command.add_argument("symbol", help="Symbol name or qualified name")

    callees_command = commands.add_parser("callees", help="Find direct callees")
    callees_command.add_argument("repository", help="Indexed repository name")
    callees_command.add_argument("symbol", help="Symbol name or qualified name")

    impact_command = commands.add_parser("impact", help="Analyze change impact")
    impact_command.add_argument("repository", help="Indexed repository name")
    impact_command.add_argument("symbol", help="Symbol name or qualified name")
    impact_command.add_argument("--depth", type=int, default=3)

    path_command = commands.add_parser("path", help="Find a potential execution path")
    path_command.add_argument("repository", help="Indexed repository name")
    path_command.add_argument("start", help="Starting symbol")
    path_command.add_argument("end", help="Ending symbol")

    return parser


def _repository_name(repository_url: str) -> str:
    repository = repository_url.rstrip("/").rsplit("/", 1)[-1]
    return repository.removesuffix(".git")


def _ask_question(
    repository: str,
    question: str,
    top_k: int,
    first_step: int = 1,
    total_steps: int = 2,
    mode: str = "vector",
    depth: int = 2,
    context_limit: int = 12000,
) -> None:
    load_dotenv()
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Add it to your environment or .env file."
        )

    print(f"\n[{first_step}/{total_steps}] Retrieving relevant code...")
    from app.retrieval.search import CodeRetriever

    if mode == "vector":
        record = resolve_repository(repository)
        repository_id = record["repository_id"] if record else repository
        retrieved_chunks = CodeRetriever(repository_id).retrieve(
            question,
            top_k=max(top_k, 20),
        )
    else:
        from app.analysis.call_graph import CallGraph
        from app.analysis.repository_index import resolve_repository
        from pathlib import Path
        from app.analysis.repository_index import structural_is_stale
        from app.analysis.symbol_index import SymbolIndex
        from app.indexing.vector_store import CodeVectorStore
        from app.retrieval.bm25 import BM25Retriever
        from app.retrieval.graph_retrieval import GraphRetriever
        from app.retrieval.hybrid import HybridRetriever

        record = resolve_repository(repository)
        structural_repo_id = record["repository_id"] if record else repository
        repo_path = Path("data") / structural_repo_id
        if not repo_path.exists():
            repo_path = Path("data") / repository
        if structural_is_stale(structural_repo_id, repo_path):
            raise ValueError(
                f"Structural indexes are stale for '{repository}'. "
                f"Run: uv run python -m app.cli analyze {repository} --rebuild"
            )
        symbol_index = (
            SymbolIndex.load(structural_repo_id)
            or SymbolIndex.load(repository)
        )
        call_graph = (
            CallGraph.load(structural_repo_id)
            or CallGraph.load(repository)
        )
        if symbol_index is None:
            raise ValueError(
                f"Structural indexes are missing for '{repository}'. "
                f"Run: uv run python -m app.cli analyze {repository}"
            )

        chunks = CodeVectorStore(structural_repo_id).get_chunks()
        if mode == "hybrid":
            retriever = HybridRetriever(
                structural_repo_id,
                symbol_index,
                chunks,
            )
            retrieved_chunks = retriever.retrieve(
                question,
                top_k=max(top_k, 20),
            )
        else:
            if call_graph is None:
                raise ValueError(
                    f"Call graph is missing or stale for '{repository}'. "
                    f"Run: uv run python -m app.cli analyze {repository} --rebuild"
                )
            hybrid = HybridRetriever(
                structural_repo_id,
                symbol_index,
                chunks,
            )
            retriever = GraphRetriever(
                repository,
                hybrid,
                symbol_index,
                call_graph,
                max_context_chars=context_limit,
            )
            if top_k < 1:
                raise ValueError("top-k must be at least 1")
            if depth < 1:
                raise ValueError("Graph depth must be at least 1")
            retrieved_chunks = retriever.retrieve(
                question,
                top_k=top_k,
                depth=depth,
            )

    from app.retrieval.context_selection import select_context

    retrieved_chunks = select_context(
        retrieved_chunks,
        top_k=top_k,
        max_context_chars=context_limit,
        reserve_graph_slots=1 if mode == "graph" else 0,
    )

    if retrieved_chunks:
        print(f"Retrieved {len(retrieved_chunks)} code chunk(s):")
        for chunk in retrieved_chunks:
            metadata = chunk["metadata"]
            print(
                f"  {metadata['file_path']}:"
                f"{metadata['start_line']}-{metadata['end_line']}"
            )
    else:
        print("No matching code chunks were found.")

    print(f"\n[{first_step + 1}/{total_steps}] Generating an answer...")
    from app.generation.answer import generate_answer

    print("\nAnswer:\n")
    print(generate_answer(question, retrieved_chunks))


def _structural_ids(repository: str) -> tuple[str, str]:
    from app.analysis.repository_index import resolve_repository

    record = resolve_repository(repository)
    structural_id = record["repository_id"] if record else repository
    return structural_id, repository


def _load_structure(repository: str):
    from app.analysis.call_graph import CallGraph
    from app.analysis.symbol_index import SymbolIndex
    from pathlib import Path
    from app.analysis.repository_index import structural_is_stale

    structural_id, _ = _structural_ids(repository)
    repo_path = Path("data") / structural_id
    if not repo_path.exists():
        repo_path = Path("data") / repository
    if structural_is_stale(structural_id, repo_path):
        raise ValueError(
            f"Structural indexes are stale for '{repository}'. "
            f"Run: uv run python -m app.cli analyze {repository} --rebuild"
        )
    symbol_index = SymbolIndex.load(structural_id) or SymbolIndex.load(repository)
    call_graph = CallGraph.load(structural_id) or CallGraph.load(repository)
    if symbol_index is None:
        raise ValueError(
            f"Structural indexes are missing for '{repository}'. "
            f"Run: uv run python -m app.cli analyze {repository}"
        )
    return symbol_index, call_graph


def _find_single_symbol(repository: str, query: str) -> dict:
    symbol_index, _ = _load_structure(repository)
    matches = symbol_index.lookup(query)
    if not matches:
        raise ValueError(
            f"Symbol '{query}' cannot be found in repository '{repository}'."
        )
    if len(matches) > 1:
        names = "\n".join(
            f"  - {match['qualified_name']}"
            for match in matches
        )
        raise ValueError(
            f"Symbol '{query}' is ambiguous. Matching candidates:\n{names}"
        )
    return matches[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in {"ask", "demo"} and args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.command in {"ask", "demo"} and args.depth < 1:
        parser.error("--depth must be at least 1")
    if args.command in {"ask", "demo"} and args.context_limit < 1:
        parser.error("--context-limit must be at least 1")

    if args.command == "index":
        from app.ingestion.index_repository import index_repository

        print("[1/1] Cloning and indexing repository...")
        result = index_repository(args.repository_url)
        print(f"\n{result['message']}")
        print(f"Repository: {result['repository']}")
        print(f"Python files found: {result['files_found']}")
        print(f"Code chunks created: {result['chunks_created']}")
        return 0

    if args.command == "ask":
        _ask_question(
            args.repository,
            args.question,
            args.top_k,
            mode=args.mode,
            depth=args.depth,
            context_limit=args.context_limit,
        )
        return 0

    if args.command == "demo":
        repository = _repository_name(args.repository_url)
        from app.analysis.repository_index import canonical_repository_id
        from app.indexing.vector_store import CodeVectorStore

        repository_id = canonical_repository_id(args.repository_url)
        vector_store = CodeVectorStore(repository_id)
        chunk_count = vector_store.collection.count()
        question_first_step = 1
        total_steps = 2

        if chunk_count:
            print(
                f"Using existing index for {repository} "
                f"({chunk_count} code chunks)."
            )
        else:
            from app.ingestion.index_repository import index_repository

            print("[1/3] Indexing repository...")
            result = index_repository(args.repository_url)
            question_first_step = 2
            total_steps = 3
            print(
                f"Indexed {result['repository']}: "
                f"{result['files_found']} Python file(s), "
                f"{result['chunks_created']} code chunk(s)."
            )
            repository = result["repository"]

        print(f"Question: {args.question}")
        _ask_question(
            repository,
            args.question,
            args.top_k,
            first_step=question_first_step,
            total_steps=total_steps,
            mode=args.mode,
            depth=args.depth,
            context_limit=args.context_limit,
        )
        return 0

    if args.command == "analyze":
        from pathlib import Path
        from git import Repo
        from app.analysis.repository_analyzer import analyze_repository
        from app.analysis.repository_index import resolve_repository

        record = resolve_repository(args.repository)
        structural_id = record["repository_id"] if record else args.repository
        repo_path = Path("data") / structural_id
        if not repo_path.exists():
            repo_path = Path("data") / args.repository
        if not repo_path.exists():
            raise ValueError(
                f"Repository '{args.repository}' is not indexed or cloned."
            )
        try:
            repo_url = Repo(repo_path).remotes.origin.url
        except Exception:
            repo_url = args.repository

        print("[1/1] Rebuilding structural indexes...")
        result = analyze_repository(repo_url, args.repository, repo_path)
        if not result["structural_complete"]:
            raise ValueError(
                f"Structural analysis failed: {result['structural_error']}"
            )
        print(
            f"Analyzed {result['repository']}: "
            f"{result['files_found']} Python file(s), "
            f"{result['symbols']} symbol(s), "
            f"{result['graph_nodes']} graph node(s), "
            f"{result['resolved_edges']} resolved edge(s)."
        )
        return 0

    if args.command == "symbol":
        _, _ = _load_structure(args.repository)
        from app.analysis.symbol_index import SymbolIndex
        from app.analysis.repository_index import resolve_repository

        record = resolve_repository(args.repository)
        structural_id = record["repository_id"] if record else args.repository
        index = SymbolIndex.load(structural_id) or SymbolIndex.load(args.repository)
        matches = index.lookup(args.symbol) if index else []
        if not matches:
            raise ValueError(
                f"Symbol '{args.symbol}' cannot be found in repository '{args.repository}'."
            )
        for match in matches:
            print(
                f"{match['qualified_name']} [{match['symbol_type']}] "
                f"{match['file_path']}:{match['start_line']}-{match['end_line']}"
            )
        return 0

    if args.command in {"callers", "callees", "impact", "path"}:
        symbol_index, call_graph = _load_structure(args.repository)
        if call_graph is None:
            raise ValueError(
                f"Call graph is missing or stale for '{args.repository}'. "
                f"Run: uv run python -m app.cli analyze {args.repository} --rebuild"
            )

        if args.command == "path":
            start = _find_single_symbol(args.repository, args.start)
            end = _find_single_symbol(args.repository, args.end)
            path = call_graph.path(
                start["symbol_id"],
                end["symbol_id"],
            )
            if path is None:
                raise ValueError(
                    f"No call graph path exists from '{start['qualified_name']}' "
                    f"to '{end['qualified_name']}'."
                )
            for item in path:
                print(
                    f"{item['qualified_name']} "
                    f"[{item['file_path']}:{item['start_line']}-{item['end_line']}]"
                )
            return 0

        target = _find_single_symbol(args.repository, args.symbol)
        if args.command == "callers":
            matches = call_graph.callers(target["symbol_id"])
        elif args.command == "callees":
            matches = call_graph.callees(target["symbol_id"])
        else:
            matches = call_graph.impact(target["symbol_id"], args.depth)
        if not matches:
            print("No matching graph relationships found.")
        for match in matches:
            print(
                f"{match['qualified_name']} "
                f"[{match['file_path']}:{match['start_line']}-{match['end_line']}]"
            )
        return 0

    parser.error(
        "Choose one of: index, ask, demo, analyze, symbol, callers, callees, impact, path"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

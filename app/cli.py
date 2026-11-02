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
) -> None:
    load_dotenv()
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError(
            "OPENROUTER_API_KEY is missing. Add it to your environment or .env file."
        )

    print(f"\n[{first_step}/{total_steps}] Retrieving relevant code...")
    from app.retrieval.search import CodeRetriever

    retrieved_chunks = CodeRetriever(repository).retrieve(question, top_k=top_k)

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in {"ask", "demo"} and args.top_k < 1:
        parser.error("--top-k must be at least 1")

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
        _ask_question(args.repository, args.question, args.top_k)
        return 0

    if args.command == "demo":
        repository = _repository_name(args.repository_url)
        from app.indexing.vector_store import CodeVectorStore

        vector_store = CodeVectorStore(repository)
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
        )
        return 0

    parser.error("Choose one of: index, ask, demo")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

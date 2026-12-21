"""Run a retrieval-only comparison without modifying the saved evaluation."""

import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from app.analysis.call_graph import CallGraph
from app.analysis.repository_index import load_registry
from app.analysis.symbol_index import SymbolIndex
from app.indexing.embeddings import EmbeddingGenerator
from app.indexing.vector_store import CodeVectorStore
from app.retrieval.context_selection import select_context
from app.retrieval.graph_retrieval import GraphRetriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.search import CodeRetriever
from evaluation.run_evaluation import (
    CONTEXT_LIMIT,
    FINAL_TOP_K,
    score_retrieval,
)


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "evaluation"
DATASET_PATH = EVALUATION_DIR / "dataset.json"
BASELINE_PATH = EVALUATION_DIR / "results.json"
OUTPUT_PATH = EVALUATION_DIR / "retrieval_comparison.json"
REPORT_PATH = EVALUATION_DIR / "retrieval_comparison.md"
CSV_PATH = EVALUATION_DIR / "retrieval_comparison.csv"
RUN_NAMES = ("vector", "hybrid", "graph_no_reserve", "graph_reserved")
BASELINE_NAMES = {
    "vector": "vector",
    "hybrid": "hybrid",
    "graph_no_reserve": "graph",
    "graph_reserved": "graph",
}


def _pace(last_request: float, delay: float) -> None:
    elapsed = time.perf_counter() - last_request
    if elapsed < delay:
        time.sleep(delay - elapsed)


def _load_caches(questions: list[dict]) -> dict[str, dict]:
    caches = {}
    registry = {
        item["repository_id"]: item
        for item in load_registry()["repositories"]
    }
    for question in questions:
        repository_id = question["repository_id"]
        if repository_id in caches:
            continue
        if repository_id not in registry:
            raise ValueError(f"Repository is not registered: {repository_id}")
        store = CodeVectorStore(repository_id)
        if store.collection.count() == 0:
            raise RuntimeError(f"Vector index is empty: {repository_id}")
        symbols = SymbolIndex.load(repository_id)
        graph = CallGraph.load(repository_id)
        if symbols is None or graph is None:
            raise RuntimeError(
                f"Structural indexes are missing for {repository_id}; "
                "run `uv run python -m app.cli analyze <repository>` first."
            )
        chunks = store.get_chunks()
        caches[repository_id] = {
            "chunks": chunks,
            "symbols": symbols,
            "graph": graph,
        }
    return caches


def _run_retrieval(
    mode: str,
    question: dict,
    cache: dict,
    reserve_graph_slots: int,
) -> tuple[list[dict], float, float]:
    started = time.perf_counter()
    if mode == "vector":
        retrieved = CodeRetriever(question["repository_id"]).retrieve(
            question["question"],
            top_k=max(FINAL_TOP_K, 20),
        )
    else:
        hybrid = HybridRetriever(
            question["repository_id"],
            cache["symbols"],
            cache["chunks"],
        )
        if mode == "hybrid":
            retrieved = hybrid.retrieve(
                question["question"],
                top_k=max(FINAL_TOP_K, 20),
            )
        else:
            retrieved = GraphRetriever(
                question["repository_id"],
                hybrid,
                cache["symbols"],
                cache["graph"],
                max_context_chars=CONTEXT_LIMIT,
                reserve_graph_slots=reserve_graph_slots,
            ).retrieve(
                question["question"],
                top_k=FINAL_TOP_K,
                depth=2,
            )

    retrieved = select_context(
        retrieved,
        top_k=FINAL_TOP_K,
        max_context_chars=CONTEXT_LIMIT,
        reserve_graph_slots=reserve_graph_slots if mode.startswith("graph") else 0,
    )
    precision, recall, _ = score_retrieval(
        retrieved,
        question["expected_chunks"],
    )
    return retrieved, precision, recall


def _metric(precision: float | None, recall: float | None) -> dict:
    return {"precision_at_5": precision, "recall_at_5": recall}


def _aggregate(
    question_rows: list[dict],
    run_name: str,
) -> dict:
    rows = [row["runs"][run_name] for row in question_rows]
    return {
        "precision_at_5": sum(row["precision_at_5"] for row in rows) / len(rows),
        "recall_at_5": sum(row["recall_at_5"] for row in rows) / len(rows),
        "questions": len(rows),
    }


def _baseline_aggregate(baseline: dict, mode: str, repository: str | None = None) -> dict:
    records = baseline["questions"]
    if repository is not None:
        records = [
            record for record in records
            if record["repository_name"] == repository
        ]
    rows = [
        record["approaches"][mode]
        for record in records
        if record["approaches"][mode].get("precision_at_5") is not None
    ]
    return {
        "precision_at_5": sum(row["precision_at_5"] for row in rows) / len(rows),
        "recall_at_5": sum(row["recall_at_5"] for row in rows) / len(rows),
        "questions": len(rows),
    }


def _write_outputs(
    dataset: dict,
    baseline: dict,
    question_rows: list[dict],
) -> None:
    aggregate = {
        "baseline": {
            mode: _baseline_aggregate(baseline, mode)
            for mode in ("vector", "hybrid", "graph")
        },
        "rerun": {
            mode: _aggregate(question_rows, mode)
            for mode in RUN_NAMES
        },
    }
    repositories = sorted({
        question["repository_name"]
        for question in dataset["questions"]
    })
    by_repository = {}
    for repository in repositories:
        selected = [
            row for row in question_rows
            if row["repository_name"] == repository
        ]
        by_repository[repository] = {
            "baseline": {
                mode: _baseline_aggregate(baseline, mode, repository)
                for mode in ("vector", "hybrid", "graph")
            },
            "rerun": {
                mode: _aggregate(selected, mode)
                for mode in RUN_NAMES
            },
        }

    output = {
        "metadata": {
            "dataset_questions": len(dataset["questions"]),
            "final_top_k": FINAL_TOP_K,
            "context_limit_code_characters": CONTEXT_LIMIT,
            "context_budget_counts": "code only; metadata and formatting excluded",
            "graph_keyword_candidate_pool": 100,
            "answer_generation": False,
            "baseline_file": str(BASELINE_PATH.relative_to(ROOT)),
            "ground_truth_modified": False,
        },
        "aggregate": aggregate,
        "by_repository": by_repository,
        "questions": question_rows,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "question_id", "repository", "mode", "baseline_precision_at_5",
            "rerun_precision_at_5", "precision_delta", "baseline_recall_at_5",
            "rerun_recall_at_5", "recall_delta",
        ])
        writer.writeheader()
        for row in question_rows:
            for run_name, baseline_mode in BASELINE_NAMES.items():
                old = row["baseline"].get(baseline_mode)
                new = row["runs"][run_name]
                writer.writerow({
                    "question_id": row["question_id"],
                    "repository": row["repository_name"],
                    "mode": run_name,
                    "baseline_precision_at_5": old["precision_at_5"] if old else "",
                    "rerun_precision_at_5": new["precision_at_5"],
                    "precision_delta": (
                        new["precision_at_5"] - old["precision_at_5"]
                        if old else ""
                    ),
                    "baseline_recall_at_5": old["recall_at_5"] if old else "",
                    "rerun_recall_at_5": new["recall_at_5"],
                    "recall_delta": (
                        new["recall_at_5"] - old["recall_at_5"]
                        if old else ""
                    ),
                })
            no_reserve = row["runs"]["graph_no_reserve"]
            reserved = row["runs"]["graph_reserved"]
            writer.writerow({
                "question_id": row["question_id"],
                "repository": row["repository_name"],
                "mode": "graph_reserved_vs_no_reserve",
                "baseline_precision_at_5": no_reserve["precision_at_5"],
                "rerun_precision_at_5": reserved["precision_at_5"],
                "precision_delta": (
                    reserved["precision_at_5"] - no_reserve["precision_at_5"]
                ),
                "baseline_recall_at_5": no_reserve["recall_at_5"],
                "rerun_recall_at_5": reserved["recall_at_5"],
                "recall_delta": reserved["recall_at_5"] - no_reserve["recall_at_5"],
            })

    lines = [
        "# CodeLens Retrieval-Only Comparison",
        "",
        f"- Questions: {len(dataset['questions'])}",
        f"- Context: at most {FINAL_TOP_K} chunks / {CONTEXT_LIMIT} code characters.",
        "- Character budget counts code only; metadata and prompt formatting are excluded.",
        "- Graph candidates must appear in the top 100 BM25 results and are ordered by graph distance, then BM25 score.",
        "- No answer generation or judging was run. Existing `results.json` was read as baseline and not modified.",
        "",
        "## Aggregate results",
        "",
        "| Run | Precision@5 | Recall@5 | Baseline | Δ Precision | Δ Recall |",
        "|---|---:|---:|---|---:|---:|",
    ]
    run_baseline = {
        "vector": "vector",
        "hybrid": "hybrid",
        "graph_no_reserve": "graph",
        "graph_reserved": "graph",
    }
    for run_name in RUN_NAMES:
        new = aggregate["rerun"][run_name]
        old = aggregate["baseline"][run_baseline[run_name]]
        lines.append(
            f"| {run_name} | {new['precision_at_5']:.3f} | "
            f"{new['recall_at_5']:.3f} | {run_baseline[run_name]} | "
            f"{new['precision_at_5'] - old['precision_at_5']:+.3f} | "
            f"{new['recall_at_5'] - old['recall_at_5']:+.3f} |"
        )
    lines.extend([
        "",
        "## Aggregate graph reservation effect",
        "",
        "| Run | Precision@5 | Recall@5 | Δ vs no reservation |",
        "|---|---:|---:|---:|",
    ])
    graph_without = aggregate["rerun"]["graph_no_reserve"]
    graph_with = aggregate["rerun"]["graph_reserved"]
    lines.append(
        f"| No reservation | {graph_without['precision_at_5']:.3f} | "
        f"{graph_without['recall_at_5']:.3f} | — |"
    )
    lines.append(
        f"| Reserve up to one | {graph_with['precision_at_5']:.3f} | "
        f"{graph_with['recall_at_5']:.3f} | "
        f"ΔP {graph_with['precision_at_5'] - graph_without['precision_at_5']:+.3f}; "
        f"ΔR {graph_with['recall_at_5'] - graph_without['recall_at_5']:+.3f} |"
    )
    lines.extend([
        "",
        "## Per-question changes from saved baseline",
        "",
        "| ID | Run | P@5 old | P@5 new | ΔP | R@5 old | R@5 new | ΔR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in question_rows:
        for run_name, baseline_mode in BASELINE_NAMES.items():
            old = row["baseline"].get(baseline_mode)
            new = row["runs"][run_name]
            if old:
                lines.append(
                    f"| {row['question_id']} | {run_name} | "
                    f"{old['precision_at_5']:.3f} | "
                    f"{new['precision_at_5']:.3f} | "
                    f"{new['precision_at_5'] - old['precision_at_5']:+.3f} | "
                    f"{old['recall_at_5']:.3f} | {new['recall_at_5']:.3f} | "
                    f"{new['recall_at_5'] - old['recall_at_5']:+.3f} |"
                )
            else:
                lines.append(
                    f"| {row['question_id']} | {run_name} | N/A | "
                    f"{new['precision_at_5']:.3f} | N/A | N/A | "
                    f"{new['recall_at_5']:.3f} | N/A |"
                )
    lines.extend([
        "",
        "## Graph reservation: per-question comparison",
        "",
        "| ID | P@5 no reserve | P@5 reserved | ΔP | R@5 no reserve | R@5 reserved | ΔR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in question_rows:
        no_reserve = row["runs"]["graph_no_reserve"]
        reserved = row["runs"]["graph_reserved"]
        lines.append(
            f"| {row['question_id']} | {no_reserve['precision_at_5']:.3f} | "
            f"{reserved['precision_at_5']:.3f} | "
            f"{reserved['precision_at_5'] - no_reserve['precision_at_5']:+.3f} | "
            f"{no_reserve['recall_at_5']:.3f} | {reserved['recall_at_5']:.3f} | "
            f"{reserved['recall_at_5'] - no_reserve['recall_at_5']:+.3f} |"
        )
    lines.extend([
        "",
        "A reserved graph candidate is selected only when a whole chunk fits the code-character budget. If no graph candidate fits, selection fills the remaining slots with hybrid-ranked chunks. Reservation is an experiment, not a relevance guarantee; compare the no-reservation results, including questions where reservation regresses.",
        "",
        "These results measure this dataset and index state only; they are not a general performance claim.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env", override=True)
    if not os.getenv("JINA_API_KEY"):
        raise ValueError(
            "JINA_API_KEY is missing; retrieval comparison requires the configured embedding service."
        )
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if len(dataset["questions"]) != 20:
        raise ValueError(
            f"Expected the existing 20-question dataset, found {len(dataset['questions'])}."
        )
    if len(baseline.get("questions", [])) != len(dataset["questions"]):
        raise ValueError("Saved baseline does not match the dataset question count.")

    caches = _load_caches(dataset["questions"])
    embedding_generator = EmbeddingGenerator()
    embeddings = {}
    delay = float(os.getenv("CODELENS_EVAL_REQUEST_DELAY", "2.0"))
    last_request = time.perf_counter()
    for question in dataset["questions"]:
        _pace(last_request, delay)
        embeddings[question["question_id"]] = embedding_generator.embed_query(
            question["question"]
        )
        last_request = time.perf_counter()

    by_question = {
        record["question_id"]: record
        for record in baseline["questions"]
    }
    original_embed_query = EmbeddingGenerator.embed_query

    def cached_query_embedding(self, question_text: str) -> list[float]:
        for item in dataset["questions"]:
            if item["question"] == question_text:
                return embeddings[item["question_id"]]
        return original_embed_query(self, question_text)

    EmbeddingGenerator.embed_query = cached_query_embedding
    question_rows = []
    try:
        for question in dataset["questions"]:
            baseline_record = by_question[question["question_id"]]
            row = {
                "question_id": question["question_id"],
                "repository_name": question["repository_name"],
                "question": question["question"],
                "baseline": {},
                "runs": {},
            }
            for mode in ("vector", "hybrid", "graph"):
                old = baseline_record["approaches"][mode]
                if old.get("precision_at_5") is not None:
                    row["baseline"][mode] = _metric(
                        old["precision_at_5"],
                        old["recall_at_5"],
                    )

            for run_name in RUN_NAMES:
                if run_name == "vector":
                    mode = "vector"
                    reserve = 0
                elif run_name == "hybrid":
                    mode = "hybrid"
                    reserve = 0
                else:
                    mode = "graph"
                    reserve = 1 if run_name == "graph_reserved" else 0
                retrieved, precision, recall = _run_retrieval(
                    mode,
                    question,
                    caches[question["repository_id"]],
                    reserve,
                )
                row["runs"][run_name] = {
                    **_metric(precision, recall),
                    "retrieved_chunks": [
                        {
                            "chunk_id": chunk.get("chunk_id"),
                            "metadata": chunk.get("metadata", {}),
                            "graph_expanded": bool(chunk.get("graph_expanded")),
                            "graph_distance": chunk.get("graph_distance"),
                        }
                        for chunk in retrieved
                    ],
                }
            question_rows.append(row)
            print(f"Compared {question['question_id']}", flush=True)
    finally:
        EmbeddingGenerator.embed_query = original_embed_query

    _write_outputs(dataset, baseline, question_rows)
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    print(f"Wrote {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

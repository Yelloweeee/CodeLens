"""Run the small, source-grounded CodeLens retrieval evaluation."""

import csv
import argparse
from collections import Counter
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from app.analysis.call_graph import CallGraph
from app.analysis.repository_index import load_registry
from app.analysis.symbol_index import SymbolIndex
from app.generation.answer import MODEL_NAME, generate_answer
from app.indexing.embeddings import EmbeddingGenerator
from app.indexing.vector_store import CodeVectorStore
from app.retrieval.graph_retrieval import GraphRetriever
from app.retrieval.context_selection import select_context
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.search import CodeRetriever


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVALUATION_DIR / "dataset.json"
RESULTS_PATH = EVALUATION_DIR / "results.json"
CSV_PATH = EVALUATION_DIR / "aggregate.csv"
REPORT_PATH = EVALUATION_DIR / "report.md"
MODES = ("vector", "hybrid", "graph")
MODE_LABELS = {
    "vector": "Vector RAG",
    "hybrid": "Hybrid RAG",
    "graph": "Graph-enhanced RAG",
}
CONTEXT_LIMIT = 12000
FINAL_TOP_K = 5
DEFAULT_FREE_JUDGE_MODEL = "google/gemma-4-31b-it:free"


def _normalize_path(value: str) -> str:
    return value.replace("\\", "/").lstrip("./").casefold()


def _symbol_matches(expected: str, actual: str) -> bool:
    if not expected:
        return True
    expected = expected.casefold().replace(" ", "")
    actual = actual.casefold().replace(" ", "")
    return actual == expected or actual.endswith("." + expected) or expected.endswith("." + actual)


def score_retrieval(
    results: list[dict],
    expected_chunks: list[dict],
) -> tuple[float, float, list[dict]]:
    matched_ground_truth: set[int] = set()
    unique_retrieved: set[tuple[str, int, int, str]] = set()
    matched_details = []

    for result in results[:FINAL_TOP_K]:
        metadata = result.get("metadata") or result
        path = _normalize_path(str(metadata.get("file_path", "")))
        start = int(metadata.get("start_line", 0) or 0)
        end = int(metadata.get("end_line", start) or start)
        name = str(
            metadata.get("qualified_name", metadata.get("name", ""))
        )
        identity = (path, start, end, name.casefold())
        if identity in unique_retrieved:
            continue

        candidates = []
        for expected_index, expected in enumerate(expected_chunks):
            if expected_index in matched_ground_truth:
                continue
            if path != _normalize_path(str(expected["file_path"])):
                continue
            if end < int(expected["chunk_start_line"]) or start > int(expected["chunk_end_line"]):
                continue
            if not _symbol_matches(
                str(expected.get("symbol", "")),
                name,
            ):
                continue
            overlap = min(end, int(expected["chunk_end_line"])) - max(
                start, int(expected["chunk_start_line"])
            ) + 1
            candidates.append((overlap, expected_index))

        unique_retrieved.add(identity)
        if candidates:
            _, matched_index = max(candidates)
            matched_ground_truth.add(matched_index)
            matched_details.append({
                "retrieved_file": metadata.get("file_path", ""),
                "retrieved_symbol": name,
                "retrieved_lines": [start, end],
                "ground_truth_chunk_id": expected_chunks[matched_index].get("chunk_id"),
            })

    precision = len(matched_details) / FINAL_TOP_K
    recall = (
        len(matched_ground_truth) / len(expected_chunks)
        if expected_chunks
        else 0.0
    )
    return precision, recall, matched_details


def _context_limited(
    chunks: list[dict],
    reserve_graph_slots: int = 1,
) -> list[dict]:
    return select_context(
        chunks,
        top_k=FINAL_TOP_K,
        max_context_chars=CONTEXT_LIMIT,
        reserve_graph_slots=reserve_graph_slots,
    )


def _source_context(item: dict) -> str:
    registry = load_registry()["repositories"]
    record = next(
        (repo for repo in registry if repo["repository_id"] == item["repository_id"]),
        None,
    )
    if record is None:
        raise ValueError(f"Unknown repository ID: {item['repository_id']}")
    base = ROOT / "data" / item["repository_id"]
    if not base.exists():
        base = ROOT / "data" / record["name"]
    base = base.resolve()
    source_parts = []
    for reference in item["expected_chunks"]:
        source_path = (base / reference["file_path"]).resolve()
        if base not in source_path.parents:
            raise ValueError("Dataset source path escapes repository root.")
        lines = source_path.read_text(encoding="utf-8").splitlines()
        start = max(1, int(reference["source_start_line"]))
        end = min(len(lines), int(reference["source_end_line"]))
        source_parts.append(
            f"File: {reference['file_path']} lines {start}-{end}\n"
            + "\n".join(lines[start - 1:end])
        )
    return "\n\n---\n\n".join(source_parts)


def judge_answer(
    client: OpenAI,
    model: str,
    question: str,
    generated: str,
    reference: str,
    source: str,
) -> dict:
    prompt = f"""Evaluate the answer against the reference and the original source code.
The source code is the authoritative evidence. Do not infer correctness from style.
Score exactly 1-5:
1 completely incorrect; 2 mostly incorrect; 3 partially correct;
4 mostly correct with minor inaccuracies; 5 fully correct and source-supported.
Return JSON only with integer "score" and a concise "justification".
Do not mention or infer which retrieval method produced the answer.

Question:
{question}

Reference answer:
{reference}

Generated answer:
{generated}

Relevant original source code:
{source}
"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a strict source-grounded software answer evaluator. Return only JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=500,
        response_format={"type": "json_object"},
    )
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        raise ValueError(f"Judge model {model} returned an empty response.")
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    result = json.loads(raw)
    score = int(result["score"])
    if score < 1 or score > 5:
        raise ValueError(f"Judge returned invalid score: {score}")
    justification = str(result.get("justification", "")).strip()
    if not justification:
        raise ValueError("Judge returned no justification.")
    return {
        "score": score,
        "justification": justification,
    }


def _pace(last_request_time: float, delay: float) -> None:
    elapsed = time.perf_counter() - last_request_time
    if elapsed < delay:
        time.sleep(delay - elapsed)


def _collection_chunks(repository_id: str) -> list[dict]:
    chunks = CodeVectorStore(repository_id).get_chunks()
    if not chunks:
        raise RuntimeError(f"No vector chunks found for {repository_id}")
    return chunks


def _repository_artifacts(repository_id: str):
    symbols = SymbolIndex.load(repository_id)
    graph = CallGraph.load(repository_id)
    if symbols is None or graph is None:
        raise RuntimeError(f"Structural index unavailable for {repository_id}")
    return symbols, graph


def _aggregate(records: list[dict]) -> list[dict]:
    summaries = []
    for mode in MODES:
        all_rows = [
            record["approaches"][mode]
            for record in records
        ]
        rows = [row for row in all_rows if row.get("status") == "completed"]
        timed_rows = [
            row for row in rows
            if isinstance(row.get("response_time_seconds"), (int, float))
        ]
        retrieval_rows = [
            row for row in all_rows
            if row.get("precision_at_5") is not None
        ]
        judged_rows = [
            row for row in all_rows
            if row.get("answer_correctness") is not None
        ]
        summaries.append({
            "mode": mode,
            "label": MODE_LABELS[mode],
            "completed": len(rows),
            "failed": sum(row.get("status") != "completed" for row in all_rows),
            "precision_at_5": (
                sum(row["precision_at_5"] for row in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows else None
            ),
            "recall_at_5": (
                sum(row["recall_at_5"] for row in retrieval_rows) / len(retrieval_rows)
                if retrieval_rows else None
            ),
            "answer_correctness": (
                sum(row["answer_correctness"]["score"] for row in judged_rows) / len(judged_rows)
                if judged_rows else None
            ),
            "average_response_time_seconds": (
                sum(row["response_time_seconds"] for row in timed_rows) / len(timed_rows)
                if timed_rows else None
            ),
            "response_time_count": len(timed_rows),
            "judged": len(judged_rows),
            "judge_failures": len(rows) - len(judged_rows),
        })
    return summaries


def _write_aggregate_csv(results: dict) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "scope", "repository", "mode", "completed", "failed", "judged",
            "judge_failures", "precision_at_5", "recall_at_5",
            "answer_correctness", "average_response_time_seconds",
            "response_time_count",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        groups = [("overall", "all repositories", results["aggregate"])]
        groups.extend(
            ("repository", repository, metrics)
            for repository, metrics in results.get("by_repository", {}).items()
        )
        for scope, repository, metrics in groups:
            for item in metrics:
                writer.writerow({
                    "scope": scope,
                    "repository": repository,
                    "mode": item["mode"],
                    "completed": item["completed"],
                    "failed": item["failed"],
                    "judged": item["judged"],
                    "judge_failures": item["judge_failures"],
                    "precision_at_5": item["precision_at_5"],
                    "recall_at_5": item["recall_at_5"],
                    "answer_correctness": item["answer_correctness"],
                    "average_response_time_seconds": item["average_response_time_seconds"],
                    "response_time_count": item["response_time_count"],
                })


def _write_outputs(dataset: list[dict], results: dict) -> None:
    RESULTS_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_aggregate_csv(results)
    _write_report(dataset, results)


def _format_metric(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def _write_report(dataset: list[dict], results: dict) -> None:
    summaries = results["aggregate"]
    generated_count = sum(item["completed"] for item in summaries)
    judged_count = sum(item["judged"] for item in summaries)
    lines = [
        "# CodeLens Lightweight Evaluation",
        "",
        f"- Dataset: {len(dataset)} independently source-grounded questions",
        "- Repositories: Flask (10), Web-Scraping-API (10)",
        f"- Answer model: `{results['answer_model']}`",
        f"- Judge model: `{results.get('configured_judge_model', results['judge_model'])}`",
        f"- Final context: at most {FINAL_TOP_K} chunks / {CONTEXT_LIMIT} code characters (metadata and prompt formatting excluded)",
        "- Each question ran independently without conversation history.",
        "- Retrieval metrics include retrieval-only completions; answer correctness and response times include only successful answer-generation calls.",
        "",
        "## Aggregate results",
        "",
        "Answer-generation coverage: "
        + "; ".join(
            f"{item['label']} {item['completed']}/{len(dataset)}"
            for item in summaries
        )
        + ".",
        "Judge coverage: "
        + "; ".join(
            f"{item['label']} {item['judged']}/{item['completed']}"
            for item in summaries
        )
        + f" ({judged_count}/{generated_count} total).",
        "Full response-time coverage: "
        + "; ".join(
            f"{item['label']} {item['response_time_count']}/{len(dataset)}"
            for item in summaries
        )
        + ". Resumed generations are excluded because retrieval was not repeated.",
        "",
        "| Metric | Vector RAG | Hybrid RAG | Graph-enhanced RAG |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [
        ("precision_at_5", "Precision@5"),
        ("recall_at_5", "Recall@5"),
        ("answer_correctness", "Average answer correctness (/5)"),
        ("average_response_time_seconds", "Average response time (seconds)"),
    ]:
        lines.append(
            "| " + label + " | "
            + " | ".join(
                _format_metric(next(item[key] for item in summaries if item["mode"] == mode))
                for mode in MODES
            )
            + " |"
        )
    lines.extend(["", "## Per-repository results", ""])
    for repo_name in sorted({item["repository_name"] for item in results["questions"]}):
        lines.extend([f"### {repo_name}", ""])
        lines.append("| Metric | Vector | Hybrid | Graph |")
        lines.append("|---|---:|---:|---:|")
        repo_summary = results.get("by_repository", {}).get(repo_name, [])
        for metric, label in [
            ("precision_at_5", "Precision@5"),
            ("recall_at_5", "Recall@5"),
            ("answer_correctness", "Correctness (/5)"),
            ("response_time_seconds", "Response time (s)"),
        ]:
            vals = []
            summary_key = {
                "precision_at_5": "precision_at_5",
                "recall_at_5": "recall_at_5",
                "answer_correctness": "answer_correctness",
                "response_time_seconds": "average_response_time_seconds",
            }[metric]
            for mode in MODES:
                vals.append(next(
                    (row[summary_key] for row in repo_summary if row["mode"] == mode),
                    None,
                ))
            lines.append("| " + label + " | " + " | ".join(_format_metric(v) for v in vals) + " |")
        lines.append("")

    lines.extend([
        "## Graph expansion examples",
        "",
        "Examples are determined by comparing the graph and hybrid retrieval matches against the same source-ground-truth chunks.",
        "",
    ])
    examples = []
    for record in results["questions"]:
        hybrid = record["approaches"]["hybrid"]
        graph = record["approaches"]["graph"]
        if (
            hybrid.get("precision_at_5") is None
            or graph.get("precision_at_5") is None
        ):
            continue
        delta = graph.get("recall_at_5", 0) - hybrid.get("recall_at_5", 0)
        if delta:
            examples.append((delta, record))
    for delta, record in sorted(examples, key=lambda pair: pair[0], reverse=True)[:3]:
        if delta > 0:
            lines.append(
                f"- **Improved** (`{record['question_id']}`, {record['repository_name']}): "
                f"Recall@5 changed by {delta:+.3f}. {record['question']}"
            )
    improvements = [pair for pair in examples if pair[0] > 0]
    reductions = [pair for pair in examples if pair[0] < 0]
    for delta, record in sorted(reductions, key=lambda pair: pair[0])[:3]:
        lines.append(
            f"- **Reduced** (`{record['question_id']}`, {record['repository_name']}): "
            f"Recall@5 changed by {delta:+.3f}. {record['question']}"
        )
    if not improvements:
        lines.append("- **Improved:** no positive Recall@5 change was observed.")
    if not reductions:
        lines.append("- **Reduced:** no negative Recall@5 change was observed.")
    unchanged = [
        record for record in results["questions"]
        if record["approaches"]["hybrid"].get("precision_at_5") is not None
        and record["approaches"]["graph"].get("precision_at_5") is not None
        and record["approaches"]["hybrid"].get("recall_at_5")
        == record["approaches"]["graph"].get("recall_at_5")
    ]
    for record in unchanged[:3]:
        lines.append(
            f"- **No recall change** (`{record['question_id']}`, {record['repository_name']}): "
            f"both Recall@5 values were {_format_metric(record['approaches']['graph']['recall_at_5'])}. "
            f"{record['question']}"
        )
    if not examples and not unchanged:
        lines.append("- No completed hybrid/graph pairs were available to compare.")

    failures = [
        (record["question_id"], mode, value)
        for record in results["questions"]
        for mode, value in record["approaches"].items()
        if value.get("status") != "completed" or value.get("judge_error")
    ]
    lines.extend(["", "## Failures and limitations", ""])
    empty_completed_answers = sum(
        row.get("status") == "completed" and row.get("answer") == ""
        for record in results["questions"]
        for row in record["approaches"].values()
    )
    if empty_completed_answers:
        lines.append(
            f"- {empty_completed_answers} completed generation record(s) had an "
            "empty answer body; they remain completed, are not regenerated, and "
            "will be judged as empty responses."
        )
    verification = results.get("metadata", {}).get("judge_verification")
    if verification and verification.get("status") != "verified":
        lines.append(
            f"- Judge model verification `{verification.get('model', 'unknown')}` "
            f"did not complete: {verification.get('error', 'no successful response')}"
        )
    judge_run = results.get("metadata", {}).get("judge_run", {})
    if judge_run.get("status") == "quota_exhausted":
        lines.append(
            f"- Judging stopped at the daily quota with "
            f"{judge_run.get('remaining', 'an unknown number of')} answer(s) "
            f"still awaiting a score: {judge_run.get('error', 'quota exhausted')}."
        )
    if failures:
        grouped_failures = Counter(
            str(value.get("error") or value.get("judge_error"))
            for _, _, value in failures
        )
        for error, count in grouped_failures.most_common():
            lines.append(f"- {count} occurrence(s): {error}")
    else:
        lines.append("- No per-question retrieval or generation error is currently recorded.")
    lines.extend([
        "",
        "Retrieval metrics use source-path, symbol, and line-overlap matching against manually prepared expected chunk boundaries. Precision denominator is fixed at five, including when fewer results are returned. Response time includes query embedding plus retrieval and generation for successfully generated answers; embedding vectors are reused across modes. Judge calls and pacing delays are excluded. Response-time means are partial because provider limits prevented generation for every question. Results are specific to these indexes, questions, models, and this run; they are not a general performance claim.",
        "",
    ])
    retrieval_summaries = [
        item for item in summaries
        if item.get("precision_at_5") is not None
        and item.get("recall_at_5") is not None
    ]
    lines.extend(["## Measured conclusion", ""])
    if len(retrieval_summaries) == len(MODES):
        best = max(
            retrieval_summaries,
            key=lambda item: (item["recall_at_5"], item["precision_at_5"]),
        )
        lines.append(
            f"On this dataset, **{best['label']}** had the highest Recall@5 "
            f"({best['recall_at_5']:.3f}) and Precision@5 "
            f"({best['precision_at_5']:.3f}). This is a retrieval-only "
            "conclusion for these questions."
        )
    else:
        lines.append("Retrieval coverage was incomplete, so no winner is claimed.")
    if not any(item["judged"] for item in summaries):
        lines.append(
            "Answer correctness is unavailable: the configured judge API "
            "returned an error, so no correctness scores are reported."
        )
    resume_judge_model = results.get(
        "configured_judge_model",
        DEFAULT_FREE_JUDGE_MODEL,
    )
    judge_verified = (
        results.get("metadata", {}).get("judge_verification", {}).get("model")
        == resume_judge_model
        and results.get("metadata", {}).get("judge_verification", {}).get("status")
        == "verified"
    )
    judge_resume_text = (
        "to continue scoring pending generated answers; this model has already "
        "passed verification."
        if judge_verified
        else "to verify the judge with one saved answer and then score remaining "
        "generated answers."
    )
    lines.extend([
        "",
        "## Resuming",
        "",
        "When OpenRouter's free-model quota is available, run "
        "`uv run python -m evaluation.run_evaluation --judge-existing "
        f"--judge-model {resume_judge_model}` {judge_resume_text} Run "
        "`uv run python -m evaluation.run_evaluation --resume-generation` "
        "to generate missing answers from saved retrieval results without "
        "repeating retrieval. Both commands save progress after each attempt "
        "and stop on quota errors.",
    ])
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def _update_aggregates(results: dict) -> None:
    results["aggregate"] = _aggregate(results["questions"])
    results["by_repository"] = {
        repository: _aggregate([
            question for question in results["questions"]
            if question["repository_name"] == repository
        ])
        for repository in sorted({
            question["repository_name"]
            for question in results["questions"]
        })
    }


def _save_progress(dataset: list[dict], results: dict) -> None:
    _update_aggregates(results)
    results["metadata"]["judged_answers"] = sum(
        row.get("answer_correctness") is not None
        for question in results["questions"]
        for row in question["approaches"].values()
    )
    _write_outputs(dataset, results)


def _load_resumable_results(dataset: dict) -> dict:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError("evaluation/results.json does not exist.")
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    expected_ids = {item["question_id"] for item in dataset["questions"]}
    actual_records = {
        item["question_id"]: item for item in results.get("questions", [])
    }
    if set(actual_records) != expected_ids:
        raise ValueError(
            "Saved results do not contain exactly the dataset question IDs; "
            "refusing to repeat or omit evaluation work."
        )
    for question_id, record in actual_records.items():
        if any(mode not in record.get("approaches", {}) for mode in MODES):
            raise ValueError(
                f"Saved results are missing retrieval mode data for {question_id}."
            )
    results["questions"] = [
        actual_records[item["question_id"]]
        for item in dataset["questions"]
    ]
    return results


def _is_quota_exhausted(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    message = str(exc).casefold()
    return (
        status_code in {402, 429}
        or "free-models-per-day" in message
        or "insufficient credits" in message
    )


def _validate_judge_model(model: str, answer_model: str) -> None:
    if not model.endswith(":free"):
        raise ValueError(
            "The judge model must be a free OpenRouter model with a ':free' suffix."
        )
    if model == answer_model:
        raise ValueError("Judge model must differ from answer-generation model.")


def _append_attempt(row: dict, key: str, attempt: dict) -> None:
    row.setdefault(key, []).append(attempt)


def _record_generation_failure(row: dict, exc: Exception) -> str:
    error = f"{type(exc).__name__}: {exc}"
    row["status"] = "failed"
    row["generation_status"] = "failed"
    row["generation_error"] = error
    row["error"] = error
    return error


def _record_judge_result(
    results: dict,
    row: dict,
    model: str,
    judged: dict,
) -> None:
    previous_error = row.get("judge_error")
    if previous_error:
        _append_attempt(row, "judge_attempts", {
            "model": results.get("judge_model"),
            "status": "failed",
            "error": previous_error,
            "historical": True,
        })
    _append_attempt(row, "judge_attempts", {
        "model": model,
        "status": "completed",
        "score": judged["score"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    row["answer_correctness"] = judged
    row["judge_error"] = None
    row["judge_model"] = model
    results["judge_model"] = model
    results["metadata"]["judge_model"] = model


def _pending_judge_operations(results: dict) -> list[tuple[dict, str, dict]]:
    return [
        (record, mode, row)
        for record in results["questions"]
        for mode, row in record["approaches"].items()
        if row.get("answer") is not None and row.get("answer_correctness") is None
    ]


def _pending_generation_operations(results: dict) -> list[tuple[dict, str, dict]]:
    return [
        (record, mode, row)
        for record in results["questions"]
        for mode, row in record["approaches"].items()
        if row.get("status") != "completed" and row.get("answer") is None
    ]


def judge_existing_answers(dataset: dict, results: dict, model: str) -> None:
    _validate_judge_model(model, results.get("answer_model", MODEL_NAME))
    data = dataset["questions"]
    question_by_id = {item["question_id"]: item for item in data}
    operations = _pending_judge_operations(results)
    if not operations:
        print("No generated answers are waiting to be judged.")
        return

    results["configured_judge_model"] = model
    results["metadata"]["configured_judge_model"] = model
    starting_scored = sum(
        row.get("answer_correctness") is not None
        for record in results["questions"]
        for row in record["approaches"].values()
    )
    results["metadata"]["judge_run"] = {
        "model": model,
        "status": "running",
        "starting_scored": starting_scored,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    verification = results["metadata"].get("judge_verification", {})
    already_verified = (
        verification.get("model") == model
        and verification.get("status") == "verified"
    )
    delay = float(os.getenv("CODELENS_EVAL_REQUEST_DELAY", "2.0"))
    last_request = time.perf_counter()
    completed = 0
    scored_this_run = 0
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=90.0,
    )

    if not already_verified:
        print(
            f"[judge verification 1/{len(operations)}] "
            f"Testing {model} with saved answer "
            f"{operations[0][0]['question_id']} / {operations[0][1]}...",
            flush=True,
        )
        record, mode, row = operations.pop(0)
        item = question_by_id[record["question_id"]]
        _pace(last_request, delay)
        try:
            judged = judge_answer(
                client,
                model,
                item["question"],
                row["answer"],
                item["reference_answer"],
                _source_context(item),
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            verification = {
                "model": model,
                "status": "quota_exhausted" if _is_quota_exhausted(exc) else "failed",
                "error": error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            results["metadata"]["judge_verification"] = verification
            results["metadata"]["judge_run"] = {
                "model": model,
                "status": "quota_exhausted" if _is_quota_exhausted(exc) else "failed",
                "error": error,
                "remaining": len(operations) + 1,
                "scored_this_run": 0,
                "timestamp": verification["timestamp"],
            }
            _append_attempt(row, "judge_attempts", {
                "model": model,
                "status": "failed",
                "error": error,
                "timestamp": verification["timestamp"],
            })
            _save_progress(data, results)
            print(
                f"[judge verification 1/{len(operations) + 1}] failed: "
                f"{error.encode('ascii', 'backslashreplace').decode('ascii')}",
                flush=True,
            )
            last_request = time.perf_counter()
            if _is_quota_exhausted(exc):
                print(
                    "Judge quota is exhausted; saved state and stopped without "
                    "sending further requests.",
                    flush=True,
                )
                return
            raise

        _record_judge_result(results, row, model, judged)
        last_request = time.perf_counter()
        results["metadata"]["judge_verification"] = {
            "model": model,
            "status": "verified",
            "question_id": record["question_id"],
            "mode": mode,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        completed += 1
        scored_this_run = completed
        results["metadata"]["judge_run"].update({
            "status": "running",
            "scored_this_run": scored_this_run,
            "remaining": len(operations),
        })
        _save_progress(data, results)
        print(
            f"[judge verification 1/{len(operations) + 1}] passed; "
            f"saved {record['question_id']} / {mode} score={judged['score']}",
            flush=True,
        )

    total = completed + len(operations)
    for index, (record, mode, row) in enumerate(operations, start=completed + 1):
        item = question_by_id[record["question_id"]]
        _pace(last_request, delay)
        try:
            judged = judge_answer(
                client,
                model,
                item["question"],
                row["answer"],
                item["reference_answer"],
                _source_context(item),
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            _append_attempt(row, "judge_attempts", {
                "model": model,
                "status": "failed",
                "error": error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            _save_progress(data, results)
            print(
                f"[judge {index}/{total}] {record['question_id']} / {mode}: "
                f"{error.encode('ascii', 'backslashreplace').decode('ascii')}",
                flush=True,
            )
            last_request = time.perf_counter()
            if _is_quota_exhausted(exc):
                remaining = total - index + 1
                results["metadata"]["judge_run"] = {
                    "model": model,
                    "status": "quota_exhausted",
                    "error": error,
                    "remaining": remaining,
                    "scored_this_run": scored_this_run,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                _save_progress(data, results)
                print(
                    f"Judge quota exhausted; {remaining} answer(s) remain. "
                    "Progress saved; stopping.",
                    flush=True,
                )
                return
            continue

        _record_judge_result(results, row, model, judged)
        last_request = time.perf_counter()
        scored_this_run += 1
        results["metadata"]["judge_run"].update({
            "status": "running",
            "scored_this_run": scored_this_run,
            "remaining": total - index,
        })
        _save_progress(data, results)
        print(
            f"[judge {index}/{total}] {record['question_id']} / {mode}: "
            f"score={judged['score']}",
            flush=True,
        )

    remaining = len(_pending_judge_operations(results))
    results["metadata"]["judge_run"].update({
        "status": "completed" if remaining == 0 else "completed_with_errors",
        "remaining": remaining,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })
    _save_progress(data, results)


def _restore_retrieved_chunks(
    repository_id: str,
    saved_chunks: list[dict],
    indexed_chunks: list[dict],
) -> list[dict]:
    restored = []
    for saved in saved_chunks:
        metadata = saved.get("metadata") or {}
        path = _normalize_path(str(metadata.get("file_path", "")))
        start = int(metadata.get("start_line", 0) or 0)
        end = int(metadata.get("end_line", start) or start)
        name = str(metadata.get("name", ""))
        candidates = []
        for chunk in indexed_chunks:
            indexed_metadata = chunk.get("metadata") or {}
            indexed_start = int(indexed_metadata.get("start_line", 0) or 0)
            indexed_end = int(indexed_metadata.get("end_line", indexed_start) or indexed_start)
            if _normalize_path(str(indexed_metadata.get("file_path", ""))) != path:
                continue
            if indexed_end < start or indexed_start > end:
                continue
            if not _symbol_matches(
                name,
                str(indexed_metadata.get("name", "")),
            ):
                continue
            overlap = min(end, indexed_end) - max(start, indexed_start) + 1
            exact = int(indexed_start == start and indexed_end == end)
            candidates.append((exact, overlap, chunk))
        if not candidates:
            raise ValueError(
                "Cannot restore saved retrieval context without rerunning retrieval: "
                f"{repository_id} {metadata}"
            )
        candidates.sort(
            key=lambda item: (item[0], item[1], str(item[2].get("chunk_id", ""))),
            reverse=True,
        )
        chunk = dict(candidates[0][2])
        chunk["graph_expanded"] = bool(saved.get("graph_expanded"))
        restored.append(chunk)
    return _context_limited(restored)


def resume_generation(dataset: dict, results: dict) -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY is missing.")
    expected_model = results.get("answer_model", MODEL_NAME)
    if MODEL_NAME != expected_model:
        raise ValueError(
            f"Configured generation model {MODEL_NAME!r} differs from the saved "
            f"model {expected_model!r}; set OPENROUTER_MODEL to the original model."
        )
    questions = {item["question_id"]: item for item in dataset["questions"]}
    operations = _pending_generation_operations(results)
    if not operations:
        print("No answer-generation operations are waiting.")
        return

    results["configured_judge_model"] = results.get(
        "configured_judge_model",
        os.getenv("OPENROUTER_JUDGE_MODEL", DEFAULT_FREE_JUDGE_MODEL),
    )
    results["metadata"]["configured_judge_model"] = results["configured_judge_model"]
    indexed_chunks: dict[str, list[dict]] = {}
    for record, _, _ in operations:
        repository_id = record["repository_id"]
        if repository_id not in indexed_chunks:
            indexed_chunks[repository_id] = _collection_chunks(repository_id)

    print(
        f"Resuming {len(operations)} answer-generation operation(s) with "
        f"{expected_model}; saved retrievals will be reused.",
        flush=True,
    )
    delay = float(os.getenv("CODELENS_EVAL_REQUEST_DELAY", "2.0"))
    last_request = time.perf_counter()
    for index, (record, mode, row) in enumerate(operations, start=1):
        item = questions[record["question_id"]]
        try:
            context = _restore_retrieved_chunks(
                record["repository_id"],
                row.get("retrieved_chunks", []),
                indexed_chunks[record["repository_id"]],
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["generation_status"] = "not_run"
            row["generation_error"] = None
            _save_progress(dataset["questions"], results)
            print(
                f"[generation {index}/{len(operations)}] "
                f"{record['question_id']} / {mode}: context restore failed; "
                "no retrieval was repeated.",
                flush=True,
            )
            continue

        _pace(last_request, delay)
        started = time.perf_counter()
        try:
            answer = generate_answer(
                item["question"],
                context,
                conversation_history=None,
            )
            elapsed = time.perf_counter() - started
            if not answer.strip():
                raise ValueError("Answer model returned an empty response.")
        except Exception as exc:
            error = _record_generation_failure(row, exc)
            _append_attempt(row, "generation_attempts", {
                "model": expected_model,
                "status": "failed",
                "error": error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            _save_progress(dataset["questions"], results)
            print(
                f"[generation {index}/{len(operations)}] "
                f"{record['question_id']} / {mode}: "
                f"{error.encode('ascii', 'backslashreplace').decode('ascii')}",
                flush=True,
            )
            if _is_quota_exhausted(exc):
                print(
                    f"Generation quota exhausted; "
                    f"{len(operations) - index} operation(s) remain. "
                    "Progress saved; stopping.",
                    flush=True,
                )
                return
            continue

        _append_attempt(row, "generation_attempts", {
            "model": expected_model,
            "status": "completed",
            "generation_time_seconds": elapsed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        if row.get("error"):
            _append_attempt(row, "generation_attempts", {
                "model": expected_model,
                "status": "previous_error",
                "error": row["error"],
            })
        row["answer"] = answer
        row["status"] = "completed"
        row["generation_status"] = "completed"
        row["error"] = None
        row["generation_error"] = None
        if str(row.get("judge_error", "")).startswith("Not available:"):
            _append_attempt(row, "judge_attempts", {
                "model": results.get("configured_judge_model"),
                "status": "not_attempted",
                "error": row["judge_error"],
            })
            row["judge_error"] = None
        row["generation_time_seconds"] = elapsed
        row["response_time_seconds"] = None
        row["response_time_scope"] = "generation-only; retrieval was not repeated"
        last_request = time.perf_counter()
        _save_progress(dataset["questions"], results)
        print(
            f"[generation {index}/{len(operations)}] "
            f"{record['question_id']} / {mode}: saved answer "
            f"({elapsed:.2f}s generation-only)",
            flush=True,
        )


def fill_retrieval_only() -> None:
    os.chdir(ROOT)
    load_dotenv(ROOT / ".env", override=True)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    records = {record["question_id"]: record for record in results["questions"]}
    pending = [
        item for item in dataset["questions"]
        if item["question_id"] not in records
        or any(
            records[item["question_id"]]["approaches"].get(mode, {}).get("precision_at_5") is None
            for mode in MODES
        )
    ]
    if not pending:
        print("All retrieval metrics already exist.")
        return

    registry = {
        item["repository_id"]: item
        for item in load_registry()["repositories"]
    }
    caches = {}
    for item in pending:
        repository_id = item["repository_id"]
        if repository_id in caches:
            continue
        store = CodeVectorStore(repository_id)
        if store.collection.count() == 0:
            raise RuntimeError(f"Vector index unusable: {repository_id}")
        symbols, graph = _repository_artifacts(repository_id)
        caches[repository_id] = {
            "chunks": _collection_chunks(repository_id),
            "symbols": symbols,
            "graph": graph,
        }

    embedder = EmbeddingGenerator()
    embeddings = {}
    embedding_errors = {}
    delay = float(os.getenv("CODELENS_EVAL_REQUEST_DELAY", "2.0"))
    last_request = time.perf_counter()
    for item in pending:
        _pace(last_request, delay)
        try:
            embeddings[item["question_id"]] = embedder.embed_query(item["question"])
        except Exception as exc:
            embedding_errors[item["question_id"]] = f"{type(exc).__name__}: {exc}"
        last_request = time.perf_counter()

    original_embed_query = EmbeddingGenerator.embed_query

    def cached_query_embedding(self, question):
        item = next((entry for entry in pending if entry["question"] == question), None)
        if item is None:
            return original_embed_query(self, question)
        question_id = item["question_id"]
        if question_id in embedding_errors:
            raise RuntimeError(embedding_errors[question_id])
        return embeddings[question_id]

    EmbeddingGenerator.embed_query = cached_query_embedding
    try:
        for item in pending:
            record = records.get(item["question_id"])
            if record is None:
                record = {
                    "question_id": item["question_id"],
                    "repository_name": item["repository_name"],
                    "repository_id": item["repository_id"],
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "expected_chunks": item["expected_chunks"],
                    "approaches": {},
                }
                records[item["question_id"]] = record

            for mode in MODES:
                row = record["approaches"].setdefault(mode, {
                    "status": "retrieval_only",
                    "precision_at_5": None,
                    "recall_at_5": None,
                    "response_time_seconds": None,
                    "answer": None,
                    "retrieved_chunks": [],
                    "answer_correctness": None,
                    "error": None,
                    "judge_error": "Not available: OpenRouter returned insufficient credits.",
                })
                if row.get("precision_at_5") is not None:
                    continue
                _pace(last_request, delay)
                try:
                    if mode == "vector":
                        retrieved = CodeRetriever(item["repository_id"]).retrieve(
                            item["question"], top_k=max(FINAL_TOP_K, 20)
                        )
                    else:
                        hybrid = HybridRetriever(
                            item["repository_id"],
                            caches[item["repository_id"]]["symbols"],
                            caches[item["repository_id"]]["chunks"],
                        )
                        if mode == "hybrid":
                            retrieved = hybrid.retrieve(
                                item["question"], top_k=max(FINAL_TOP_K, 20)
                            )
                        else:
                            retrieved = GraphRetriever(
                                item["repository_id"],
                                hybrid,
                                caches[item["repository_id"]]["symbols"],
                                caches[item["repository_id"]]["graph"],
                                max_context_chars=CONTEXT_LIMIT,
                            ).retrieve(
                                item["question"],
                                top_k=FINAL_TOP_K,
                                depth=2,
                            )
                    retrieved = _context_limited(retrieved)
                    precision, recall, matches = score_retrieval(
                        retrieved, item["expected_chunks"]
                    )
                    row.update({
                        "precision_at_5": precision,
                        "recall_at_5": recall,
                        "matched_chunks": matches,
                        "retrieved_chunks": [
                            {
                                "chunk_id": chunk.get("chunk_id"),
                                "metadata": chunk.get("metadata", {}),
                                "graph_expanded": bool(chunk.get("graph_expanded")),
                            }
                            for chunk in retrieved
                        ],
                        "status": (
                            "completed" if row.get("answer") is not None
                            else "retrieval_only"
                        ),
                        "error": row.get("error")
                        or "Generation and judging were unavailable because of OpenRouter quota errors.",
                    })
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                last_request = time.perf_counter()

            results["questions"] = [
                records[entry["question_id"]]
                for entry in dataset["questions"]
                if entry["question_id"] in records
            ]
            results["aggregate"] = _aggregate(results["questions"])
            results["by_repository"] = {
                repository: _aggregate([
                    question for question in results["questions"]
                    if question["repository_name"] == repository
                ])
                for repository in sorted({
                    question["repository_name"]
                    for question in results["questions"]
                })
            }
            _write_outputs(dataset["questions"], results)
            print(f"Finished retrieval-only completion: {item['question_id']}")
    finally:
        EmbeddingGenerator.embed_query = original_embed_query

    results["metadata"]["retrieval_only_fill"] = True
    results["metadata"]["additional_embedding_calls"] = len(embeddings)
    results["metadata"]["judged_answers"] = sum(
        row.get("answer_correctness") is not None
        for question in results["questions"]
        for row in question["approaches"].values()
    )
    results["aggregate"] = _aggregate(results["questions"])
    results["by_repository"] = {
        repository: _aggregate([
            question for question in results["questions"]
            if question["repository_name"] == repository
        ])
        for repository in sorted({
            question["repository_name"]
            for question in results["questions"]
        })
    }
    _write_outputs(dataset["questions"], results)


def run() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--fill-retrieval-only",
        action="store_true",
        help="Complete missing retrieval metrics without further LLM calls.",
    )
    actions.add_argument(
        "--judge-existing",
        action="store_true",
        help="Judge saved answers only; the first answer verifies the free judge model.",
    )
    actions.add_argument(
        "--resume-generation",
        action="store_true",
        help="Generate missing answers using saved retrieval results without retrieving again.",
    )
    parser.add_argument(
        "--judge-model",
        help="Free OpenRouter judge model (defaults to OPENROUTER_JUDGE_MODEL or the built-in free model).",
    )
    args = parser.parse_args()
    if args.judge_model and not args.judge_existing:
        parser.error("--judge-model requires --judge-existing.")
    if args.fill_retrieval_only:
        fill_retrieval_only()
        return

    os.chdir(ROOT)
    load_dotenv(ROOT / ".env", override=True)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if args.judge_existing or args.resume_generation:
        results = _load_resumable_results(dataset)
        if args.judge_existing:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is missing.")
            model = (
                args.judge_model
                or os.getenv("OPENROUTER_JUDGE_MODEL")
                or DEFAULT_FREE_JUDGE_MODEL
            )
            judge_existing_answers(dataset, results, model)
        else:
            resume_generation(dataset, results)
        return
    if RESULTS_PATH.exists():
        raise SystemExit(
            "Saved results already exist. Refusing to repeat retrieval or generation; "
            "use --judge-existing or --resume-generation."
        )

    questions = dataset["questions"]
    if len(questions) != 20:
        raise ValueError(f"Expected 20 questions, found {len(questions)}.")
    per_repo = {}
    for item in questions:
        per_repo[item["repository_name"]] = per_repo.get(item["repository_name"], 0) + 1
    if sorted(per_repo.values()) != [10, 10]:
        raise ValueError(f"Expected 10 questions per repository: {per_repo}")

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing.")
    answer_model = MODEL_NAME
    judge_model = (
        os.getenv("OPENROUTER_JUDGE_MODEL")
        or DEFAULT_FREE_JUDGE_MODEL
    )
    _validate_judge_model(judge_model, answer_model)
    judge_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    delay = float(os.getenv("CODELENS_EVAL_REQUEST_DELAY", "2.0"))

    registry = {
        item["repository_id"]: item
        for item in load_registry()["repositories"]
    }
    caches: dict[str, dict] = {}
    for item in questions:
        repository_id = item["repository_id"]
        if repository_id not in caches:
            record = registry.get(repository_id)
            if record is None:
                raise ValueError(f"Repository not in registry: {repository_id}")
            vector_store = CodeVectorStore(repository_id)
            if vector_store.collection.count() == 0:
                raise RuntimeError(f"Vector index unusable: {repository_id}")
            symbols, graph = _repository_artifacts(repository_id)
            caches[repository_id] = {
                "chunks": _collection_chunks(repository_id),
                "symbols": symbols,
                "graph": graph,
                "vector_store": vector_store,
            }

    embedder = EmbeddingGenerator()
    embedding_cache: dict[str, list[float]] = {}
    embedding_times: dict[str, float] = {}
    embedding_errors: dict[str, str] = {}
    last_request = time.perf_counter()
    for item in questions:
        key = item["question_id"]
        _pace(last_request, delay)
        started = time.perf_counter()
        try:
            embedding_cache[key] = embedder.embed_query(item["question"])
            embedding_times[key] = time.perf_counter() - started
        except Exception as exc:
            embedding_errors[key] = f"{type(exc).__name__}: {exc}"
        last_request = time.perf_counter()

    original_embed_query = EmbeddingGenerator.embed_query

    def cached_query_embedding(self, question):
        for item in questions:
            if item["question"] == question:
                key = item["question_id"]
                if key in embedding_errors:
                    raise RuntimeError(embedding_errors[key])
                return embedding_cache[key]
        return original_embed_query(self, question)

    EmbeddingGenerator.embed_query = cached_query_embedding

    output = {
        "metadata": {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "answer_model": answer_model,
            "judge_model": judge_model,
            "configured_judge_model": judge_model,
            "context_limit_characters": CONTEXT_LIMIT,
            "final_top_k": FINAL_TOP_K,
            "answer_temperature": 0.2,
            "conversation_history": False,
            "embedding_calls": len(embedding_cache),
        },
        "answer_model": answer_model,
        "judge_model": judge_model,
        "configured_judge_model": judge_model,
        "questions": [],
    }
    last_request = time.perf_counter()
    try:
        for item in questions:
            record = {
                "question_id": item["question_id"],
                "repository_name": item["repository_name"],
                "repository_id": item["repository_id"],
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "expected_chunks": item["expected_chunks"],
                "approaches": {},
            }
            cache = caches[item["repository_id"]]
            for mode in MODES:
                row = {
                    "status": "failed",
                    "precision_at_5": None,
                    "recall_at_5": None,
                    "response_time_seconds": None,
                    "answer": None,
                    "retrieved_chunks": [],
                    "answer_correctness": None,
                    "error": None,
                    "judge_error": None,
                    "generation_status": "not_started",
                    "generation_error": None,
                }
                stage = "retrieval"
                _pace(last_request, delay)
                try:
                    started = time.perf_counter()
                    if mode == "vector":
                        retrieved = CodeRetriever(item["repository_id"]).retrieve(
                            item["question"], top_k=max(FINAL_TOP_K, 20)
                        )
                    else:
                        hybrid = HybridRetriever(
                            item["repository_id"],
                            cache["symbols"],
                            cache["chunks"],
                        )
                        if mode == "hybrid":
                            retrieved = hybrid.retrieve(
                                item["question"], top_k=max(FINAL_TOP_K, 20)
                            )
                        else:
                            graph_retriever = GraphRetriever(
                                item["repository_id"],
                                hybrid,
                                cache["symbols"],
                                cache["graph"],
                                max_context_chars=CONTEXT_LIMIT,
                            )
                            expanded = graph_retriever.retrieve(
                                item["question"],
                                top_k=FINAL_TOP_K,
                                depth=2,
                            )
                            retrieved = expanded
                    retrieved = _context_limited(retrieved)
                    precision, recall, matches = score_retrieval(
                        retrieved,
                        item["expected_chunks"],
                    )
                    row.update({
                        "precision_at_5": precision,
                        "recall_at_5": recall,
                        "matched_chunks": matches,
                        "retrieved_chunks": [
                            {
                                "chunk_id": chunk.get("chunk_id"),
                                "metadata": chunk.get("metadata", {}),
                                "graph_expanded": bool(chunk.get("graph_expanded")),
                            }
                            for chunk in retrieved
                        ],
                    })
                    retrieval_elapsed = time.perf_counter() - started
                    time.sleep(delay)
                    answer_started = time.perf_counter()
                    stage = "generation"
                    answer = generate_answer(
                        item["question"],
                        retrieved,
                        conversation_history=None,
                    )
                    generation_elapsed = time.perf_counter() - answer_started
                    row["answer"] = answer
                    row["generation_status"] = "completed"
                    row["response_time_seconds"] = (
                        embedding_times.get(item["question_id"], 0.0)
                        + retrieval_elapsed
                        + generation_elapsed
                    )
                    row["status"] = "completed"
                    last_request = time.perf_counter()

                    try:
                        _pace(last_request, delay)
                        source = _source_context(item)
                        judged = judge_answer(
                            judge_client,
                            judge_model,
                            item["question"],
                            answer,
                            item["reference_answer"],
                            source,
                        )
                        row["answer_correctness"] = judged
                        last_request = time.perf_counter()
                    except Exception as exc:
                        row["judge_error"] = f"{type(exc).__name__}: {exc}"
                        last_request = time.perf_counter()
                except Exception as exc:
                    if stage == "generation":
                        _record_generation_failure(row, exc)
                    else:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    last_request = time.perf_counter()
                record["approaches"][mode] = row
                print(
                    f"{item['question_id']} {mode} "
                    f"{row['status']} "
                    f"p@5={row['precision_at_5']} "
                    f"r@5={row['recall_at_5']} "
                    f"judge={row['answer_correctness']}"
                )
            output["questions"].append(record)
            output["aggregate"] = _aggregate(output["questions"])
            output["by_repository"] = {
                repository: _aggregate([
                    question for question in output["questions"]
                    if question["repository_name"] == repository
                ])
                for repository in sorted({
                    question["repository_name"]
                    for question in output["questions"]
                })
            }
            _write_outputs(questions, output)
    finally:
        EmbeddingGenerator.embed_query = original_embed_query

    output["aggregate"] = _aggregate(output["questions"])
    output["by_repository"] = {
        repository: _aggregate([
            question for question in output["questions"]
            if question["repository_name"] == repository
        ])
        for repository in sorted({
            question["repository_name"]
            for question in output["questions"]
        })
    }
    _write_outputs(questions, output)
    print(json.dumps(output["aggregate"], indent=2))


if __name__ == "__main__":
    run()

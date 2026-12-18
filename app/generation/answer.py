
import os
import json
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL_NAME = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3.5-super-vl:free",
)

TRUNCATED_FINISH_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "token_limit",
}


class AnswerGenerationError(RuntimeError):
    pass


def _client() -> OpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is missing from your .env file."
        )
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def _history_text(conversation_history: list[dict] | None) -> str:
    if not conversation_history:
        return ""
    parts = []
    for message in conversation_history[-12:]:
        role = message.get("role", "")
        content = str(message.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            parts.append(f"{role.upper()}: {content}")
    return "\n".join(parts)


def rewrite_retrieval_query(
    question: str,
    conversation_history: list[dict] | None,
) -> str:
    return resolve_retrieval_query(
        question,
        conversation_history,
    )["rewritten_query"]


CONTEXT_REFERENCE_RE = re.compile(
    r"\b(?:this|that|it|those|them|latter|former|previous|"
    r"second|first|same|above|mentioned|earlier)\b",
    re.IGNORECASE,
)


def resolve_retrieval_query(
    question: str,
    conversation_history: list[dict] | None,
) -> dict:
    text = question.strip()
    if not text:
        return {
            "rewritten_query": text,
            "needs_clarification": True,
            "clarification": "Which repository symbol or file should I explain?",
        }

    history = _history_text(conversation_history)
    has_reference = bool(CONTEXT_REFERENCE_RE.search(text))
    explicit_file_or_symbol = bool(
        re.search(r"(?:^|[\s`\"'])[^ \n]+(?:\.py|::|\.[A-Za-z_][\w]*)", text)
        or re.search(r"\b(?:class|function|method|file)\s+[A-Za-z_][\w.]*", text, re.I)
    )

    if not conversation_history:
        if has_reference:
            return {
                "rewritten_query": text,
                "needs_clarification": True,
                "clarification": (
                    "I need more context to identify what '"
                    f"{text}' refers to. Please name the file, function or class."
                ),
            }
        return {
            "rewritten_query": text,
            "needs_clarification": False,
            "clarification": "",
        }

    likely_follow_up = (
        has_reference
        or len(text.split()) <= 8
        or bool(re.search(r"\b(?:why|how|what|which|where|show|explain)\b", text, re.I))
    )

    if not likely_follow_up or explicit_file_or_symbol:
        return {
            "rewritten_query": text,
            "needs_clarification": False,
            "clarification": "",
        }

    prompt = f"""
Resolve the user's question using recent conversation context.

Rules:
1. Use only names and facts already present in the conversation history.
2. Preserve exact function, class and file names.
3. Do not invent symbols or repository details.
4. Keep the user's original intent.
5. If the antecedent is ambiguous or cannot be resolved reliably, do not guess.
6. Return a JSON object only:
   {{"standalone_query":"...", "needs_clarification":false, "clarification":""}}
7. For a clarification, return the original intent in no standalone query and provide a concise clarification question.

Recent conversation:
{history}

Current question:
{text}
"""
    try:
        response = _client().chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Resolve codebase conversation references for retrieval. Respond only with JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=120,
        )
        raw = (response.choices[0].message.content or "").strip()
        parsed = json.loads(raw)
        rewritten = str(
            parsed.get("standalone_query", "")
        ).strip()
        needs_clarification = bool(parsed.get("needs_clarification", False))
        clarification = str(parsed.get("clarification", "")).strip()
        if needs_clarification:
            return {
                "rewritten_query": "",
                "needs_clarification": True,
                "clarification": clarification or "Could you identify which file, function or class you mean?",
            }
        return {
            "rewritten_query": rewritten or text,
            "needs_clarification": False,
            "clarification": "",
        }
    except Exception:
        if has_reference:
            return {
                "rewritten_query": text,
                "needs_clarification": True,
                "clarification": (
                    "Could you identify which file, function or class "
                    "your reference is pointing to?"
                ),
            }
        return {
            "rewritten_query": text,
            "needs_clarification": False,
            "clarification": "",
        }


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    conversation_history: list[dict] | None = None,
) -> str:
    """
    Generate an answer using code retrieved from ChromaDB.
    """

    if not retrieved_chunks:
        return "I couldn't find relevant code in the indexed repository."

    # Prepare the retrieved code and its metadata.
    context_parts = []

    for chunk in retrieved_chunks:
        code = chunk.get("code", chunk.get("document", ""))
        metadata = chunk.get("metadata", chunk)

        file_path = metadata.get("file_path", "Unknown file")
        start_line = metadata.get("start_line", "?")
        end_line = metadata.get("end_line", "?")
        name = metadata.get("name", "Unknown symbol")

        context_parts.append(
            f"File: {file_path}\n"
            f"Symbol: {name}\n"
            f"Lines: {start_line}-{end_line}\n"
            f"Code:\n{code}"
        )

    context = "\n\n---\n\n".join(context_parts)

    history = _history_text(conversation_history)
    history_section = (
        f"\nRecent conversation context:\n{history}\n"
        "\nTreat conversation context as conversational context, not source evidence.\n"
        if history else ""
    )

    prompt = f"""
You are a helpful codebase assistant.

Answer the user's question using the retrieved repository code.

Instructions:
1. Base your answer on the provided code context.
2. Do not invent functions, files, or implementation details.
3. If the context is insufficient, explicitly say so.
4. Explain code in a beginner-friendly way when appropriate.
5. Cite relevant files and line numbers from the supplied metadata.
6. Distinguish facts from assumptions.

Retrieved code:
{context}
{history_section}

User question:
{question}
"""

    response = _client().chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You answer questions about source code "
                    "using retrieved repository context."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
        max_tokens=1500,
    )

    if not response.choices:
        raise AnswerGenerationError("Answer model returned no response choices.")

    choice = response.choices[0]
    finish_reason = str(getattr(choice, "finish_reason", "") or "").casefold()
    if finish_reason in TRUNCATED_FINISH_REASONS:
        raise AnswerGenerationError(
            "Answer model response was truncated "
            f"(finish_reason={finish_reason})."
        )

    answer = choice.message.content
    if not isinstance(answer, str) or not answer.strip():
        raise AnswerGenerationError("Answer model returned an empty response.")

    return answer


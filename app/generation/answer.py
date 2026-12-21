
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
ANSWER_TOKEN_LIMITS = (1500, 4096)
REWRITE_TOKEN_LIMIT = 1024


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
CURRENT_REPOSITORY_RE = re.compile(
    r"\bthis\s+(?:repository|repo|codebase|project)\b",
    re.IGNORECASE,
)
OVERVIEW_REFERENCE_RE = re.compile(
    r"\b(?:most important|main|core|key)\s+(?:parts?|components?|modules?|features?)"
    r"\s+of\s+this(?=[?.!]*$)",
    re.IGNORECASE,
)
ORDINAL_REFERENCE_RE = re.compile(r"\b(first|second|third)\b", re.IGNORECASE)
NUMBERED_SYMBOL_RE = re.compile(
    r"^[ \t]*(#{1,6}[ \t]+)?([1-3])[.)][ \t]+[^`\n]*"
    r"`([A-Za-z_]\w*(?:\.\w+)*)(?:\(\))?`",
    re.MULTILINE,
)
CODE_REFERENCE_RE = re.compile(r"(?<!`)`([\w./-]+)(?:\(\))?`(?!`)")
REWRITE_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.I | re.S)


def _follow_up_query(text: str, conversation_history: list[dict]) -> str | None:
    answers = [
        message["content"]
        for message in reversed(conversation_history[-12:])
        if message.get("role") == "assistant" and isinstance(message.get("content"), str)
    ]
    ordinal = ORDINAL_REFERENCE_RE.search(text)
    if ordinal:
        number = {"first": "1", "second": "2", "third": "3"}[ordinal[0].lower()]
        for answer in answers:
            matches = NUMBERED_SYMBOL_RE.findall(answer)
            headings = [(index, symbol) for heading, index, symbol in matches if heading]
            entries = headings or [(index, symbol) for _, index, symbol in matches]
            symbols = dict(entries)
            if (
                len(symbols) == len(entries)
                and len(symbols) > 1
                and "1" in symbols
                and number in symbols
            ):
                return f"{text}\nReferenced symbol: {symbols[number]}"

    for answer in answers:
        references = dict.fromkeys(
            name for name in CODE_REFERENCE_RE.findall(answer)
            if "/" in name or "." in name or "_" in name
        )
        if references:
            return f"{text}\nRecent code references: {', '.join(list(references)[:12])}"
    return None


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

    remaining_text, repository_references = CURRENT_REPOSITORY_RE.subn("", text)
    has_reference = bool(CONTEXT_REFERENCE_RE.search(remaining_text))
    if repository_references and not has_reference:
        return {
            "rewritten_query": text,
            "needs_clarification": False,
            "clarification": "",
        }

    overview_fallback = None
    overview_reference = OVERVIEW_REFERENCE_RE.search(text)
    if overview_reference and not CONTEXT_REFERENCE_RE.search(
        CURRENT_REPOSITORY_RE.sub("", text[:overview_reference.start()])
    ):
        overview_query = OVERVIEW_REFERENCE_RE.sub(r"\g<0> repository", text)
        overview_fallback = {
            "rewritten_query": overview_query,
            "needs_clarification": False,
            "clarification": "",
        }

    explicit_file_or_symbol = bool(
        re.search(r"(?:^|[\s`\"'])[^ \n]+(?:\.py|::|\.[A-Za-z_][\w]*)", text)
        or re.search(r"\b(?:class|function|method|file)\s+[A-Za-z_][\w.]*", text, re.I)
    )

    if not conversation_history:
        if overview_fallback:
            return overview_fallback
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
   A repository overview can refer to the repository selected for this chat.
   Use the previous substantive answer for short follow-ups. For ordinals such as
   "second", use the relevant numbered list. Clarification replies are not antecedents.
6. Return a JSON object only:
   {{"standalone_query":"...", "needs_clarification":false, "clarification":""}}
7. For a clarification, return the original intent in no standalone query and provide a concise clarification question.

Recent conversation:
{_history_text(conversation_history)}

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
            max_tokens=REWRITE_TOKEN_LIMIT,
        )
        raw = (response.choices[0].message.content or "").strip()
        fenced_json = REWRITE_JSON_FENCE_RE.fullmatch(raw)
        if fenced_json:
            raw = fenced_json[1]
        parsed = json.loads(raw)
        rewritten = str(
            parsed.get("standalone_query", "")
        ).strip()
        needs_clarification = bool(parsed.get("needs_clarification", False))
        clarification = str(parsed.get("clarification", "")).strip()
        if overview_fallback and (
            needs_clarification or not rewritten or rewritten == text
        ):
            return overview_fallback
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
        if overview_fallback:
            return overview_fallback
        if has_reference:
            contextual_query = _follow_up_query(text, conversation_history)
            if contextual_query:
                return {
                    "rewritten_query": contextual_query,
                    "needs_clarification": False,
                    "clarification": "",
                }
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

    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions about source code "
                "using retrieved repository context."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    completions = _client().chat.completions
    for limit in ANSWER_TOKEN_LIMITS:
        response = completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.2,
            max_tokens=limit,
        )

        if not response.choices:
            raise AnswerGenerationError("Answer model returned no response choices.")

        choice = response.choices[0]
        finish_reason = str(getattr(choice, "finish_reason", "") or "").casefold()
        if finish_reason in TRUNCATED_FINISH_REASONS:
            continue

        answer = choice.message.content
        if not isinstance(answer, str) or not answer.strip():
            raise AnswerGenerationError("Answer model returned an empty response.")
        return answer

    raise AnswerGenerationError(
        f"The answer hit the model's output limit twice (finish_reason={finish_reason}). "
        "Try asking a narrower question."
    )


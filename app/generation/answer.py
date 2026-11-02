
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3.5-super-vl:free",
)

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY is missing from your .env file."
    )

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
)


def generate_answer(question: str, retrieved_chunks: list[dict]) -> str:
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

User question:
{question}
"""

    response = client.chat.completions.create(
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

    return response.choices[0].message.content or ""


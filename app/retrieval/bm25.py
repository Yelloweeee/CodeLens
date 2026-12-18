import json
import math
import re
from collections import Counter
from pathlib import Path


CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
TOKEN = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in TOKEN.findall(text or ""):
        expanded = CAMEL_CASE.sub(" ", raw)
        tokens.extend(part.lower() for part in expanded.replace("_", " ").split())
    return tokens


class BM25Retriever:
    def __init__(
        self,
        documents: list[dict],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.term_frequencies: list[Counter[str]] = []
        self.document_lengths: list[int] = []
        self.document_frequencies: Counter[str] = Counter()

        for document in documents:
            metadata = document.get("metadata", document)
            searchable = "\n".join([
                document.get("code", ""),
                str(metadata.get("name", "")),
                str(metadata.get("qualified_name", metadata.get("name", ""))),
                str(metadata.get("file_path", "")),
                str(metadata.get("signature", "")),
                str(metadata.get("docstring", "")),
            ])
            frequencies = Counter(tokenize(searchable))
            self.term_frequencies.append(frequencies)
            self.document_lengths.append(sum(frequencies.values()))
            self.document_frequencies.update(frequencies.keys())

        self.average_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.documents:
            return []

        query_terms = tokenize(query)
        document_count = len(self.documents)
        scored = []

        for index, document in enumerate(self.documents):
            score = 0.0
            length = self.document_lengths[index]
            frequencies = self.term_frequencies[index]
            for term in set(query_terms):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequencies.get(term, 0)
                inverse_frequency = math.log(
                    1 + (
                        (document_count - document_frequency + 0.5)
                        / (document_frequency + 0.5)
                    )
                )
                normalization = (
                    frequency * (self.k1 + 1)
                    / (
                        frequency
                        + self.k1
                        * (
                            1
                            - self.b
                            + self.b * length / max(self.average_length, 1.0)
                        )
                    )
                )
                score += inverse_frequency * normalization
            if score > 0:
                scored.append((score, document))

        scored.sort(
            key=lambda item: (
                item[0],
                str(item[1].get("chunk_id", "")),
            ),
            reverse=True,
        )
        results = []
        for score, document in scored[:top_k]:
            item = document.copy()
            item["score"] = score
            item["retrieval_source"] = "keyword"
            results.append(item)
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "k1": self.k1,
            "b": self.b,
            "documents": self.documents,
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "BM25Retriever | None":
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
        if payload.get("schema_version") != 1:
            return None
        return cls(
            payload.get("documents", []),
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
        )

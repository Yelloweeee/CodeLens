from collections.abc import Iterable

from app.analysis.symbol_index import SymbolIndex
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.chunk_identity import chunk_identity
from app.retrieval.search import CodeRetriever


_chunk_id = chunk_identity


class HybridRetriever:
    def __init__(
        self,
        repo_id: str,
        symbol_index: SymbolIndex | None,
        chunks: list[dict],
        rrf_k: int = 60,
        exact_match_bonus: float = 0.1,
    ) -> None:
        self.repo_id = repo_id
        self.symbol_index = symbol_index
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.exact_match_bonus = exact_match_bonus
        self.semantic = CodeRetriever(repo_id)
        self.keyword = BM25Retriever(chunks)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        semantic_top_k: int | None = None,
        keyword_top_k: int | None = None,
    ) -> list[dict]:
        semantic_top_k = (
            semantic_top_k
            if semantic_top_k is not None
            else max(top_k, 20)
        )
        keyword_top_k = (
            keyword_top_k
            if keyword_top_k is not None
            else max(top_k, 20)
        )
        semantic_top_k = max(0, semantic_top_k)
        keyword_top_k = max(0, keyword_top_k)

        semantic_results = (
            self.semantic.retrieve(question, top_k=semantic_top_k)
            if semantic_top_k > 0
            else []
        )
        keyword_results = self.keyword.retrieve(question, top_k=keyword_top_k)

        exact_symbols = []
        symbol_results = []
        if self.symbol_index:
            exact_symbols = self.symbol_index.lookup(question)
            for symbol in exact_symbols:
                for chunk_id in symbol.get("associated_chunk_ids", []):
                    symbol_results.extend(
                        chunk for chunk in self.chunks
                        if (
                            chunk.get("chunk_id") == chunk_id
                            or chunk_identity(chunk) == str(chunk_id)
                        )
                    )

        ranked: dict[str, dict] = {}
        sources: dict[str, set[str]] = {}

        def fuse(results: Iterable[dict], source: str) -> None:
            for rank, chunk in enumerate(results, start=1):
                chunk_id = chunk_identity(chunk)
                if chunk_id not in ranked:
                    ranked[chunk_id] = chunk.copy()
                sources.setdefault(chunk_id, set()).add(source)

                ranked[chunk_id]["rrf_score"] = (
                    ranked[chunk_id].get("rrf_score", 0.0)
                    + 1.0 / (self.rrf_k + rank)
                )

        fuse(semantic_results, "semantic")
        fuse(keyword_results, "keyword")

        symbol_matches_seen: set[str] = set()
        for chunk in symbol_results:
            chunk_id = chunk_identity(chunk)
            if chunk_id in symbol_matches_seen:
                continue
            symbol_matches_seen.add(chunk_id)
            if chunk_id not in ranked:
                ranked[chunk_id] = chunk.copy()
            sources.setdefault(chunk_id, set()).add("symbol")
            ranked[chunk_id]["rrf_score"] = (
                ranked[chunk_id].get("rrf_score", 0.0)
                + (1.0 / (self.rrf_k + 1))
                + self.exact_match_bonus
            )

        final = []
        for chunk_id, chunk in ranked.items():
            chunk["retrieval_sources"] = sorted(sources.get(chunk_id, set()))
            final.append(chunk)

        final.sort(
            key=lambda chunk: (
                chunk.get("rrf_score", 0.0),
                chunk_identity(chunk),
            ),
            reverse=True,
        )
        return final[:top_k]

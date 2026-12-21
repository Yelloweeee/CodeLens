from app.analysis.call_graph import CallGraph
from app.analysis.symbol_index import SymbolIndex
from app.retrieval.chunk_identity import chunk_identity
from app.retrieval.context_selection import select_context
from app.retrieval.hybrid import HybridRetriever


_chunk_id = chunk_identity


class GraphRetriever:
    """Use graph distance, then BM25 rank, to select relevant expansions."""

    def __init__(
        self,
        repo_id: str,
        hybrid_retriever: HybridRetriever,
        symbol_index: SymbolIndex,
        call_graph: CallGraph,
        max_context_chars: int = 12000,
        reserve_graph_slots: int = 1,
        graph_keyword_top_k: int = 100,
    ) -> None:
        self.repo_id = repo_id
        self.hybrid_retriever = hybrid_retriever
        self.symbol_index = symbol_index
        self.call_graph = call_graph
        self.max_context_chars = max_context_chars
        self.reserve_graph_slots = max(0, reserve_graph_slots)
        self.graph_keyword_top_k = max(0, graph_keyword_top_k)

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        depth: int = 2,
    ) -> list[dict]:
        initial = self.hybrid_retriever.retrieve(
            question,
            top_k=max(top_k, 20),
        )

        expanded_symbol_ids = set()
        for chunk in initial:
            metadata = chunk.get("metadata", {})
            file_path = metadata.get("file_path", "")
            start = int(metadata.get("start_line", 0))
            end = int(metadata.get("end_line", 0))
            for symbol in self.symbol_index.symbols:
                if (
                    symbol["file_path"] == file_path
                    and start <= symbol["end_line"]
                    and end >= symbol["start_line"]
                ):
                    expanded_symbol_ids.add(symbol["symbol_id"])

        chunks_by_id: dict[str, dict] = {}
        for chunk in self.hybrid_retriever.chunks:
            if chunk.get("chunk_id"):
                chunks_by_id[str(chunk["chunk_id"])] = chunk
            chunks_by_id[chunk_identity(chunk)] = chunk

        keyword_candidates = self.hybrid_retriever.keyword.retrieve(
            question,
            top_k=min(
                self.graph_keyword_top_k,
                len(self.hybrid_retriever.chunks),
            ),
        )
        keyword_scores = {
            chunk_identity(chunk): float(chunk.get("score", 0.0))
            for chunk in keyword_candidates
        }

        graph_candidates: dict[str, dict] = {}
        graph_distances: dict[str, int] = {}
        for symbol_id in expanded_symbol_ids:
            visited = {symbol_id: 0}
            frontier = {symbol_id}
            for distance in range(1, depth + 1):
                next_frontier = set()
                for current_id in frontier:
                    for callee_id in self.call_graph.graph.successors(current_id):
                        if callee_id not in visited:
                            visited[callee_id] = distance
                            next_frontier.add(callee_id)
                frontier = next_frontier
                if not frontier:
                    break

            for callee_id, distance in visited.items():
                if callee_id == symbol_id:
                    continue
                descendant = dict(self.call_graph.graph.nodes[callee_id])
                for chunk_id in descendant.get("associated_chunk_ids", []):
                    chunk = chunks_by_id.get(str(chunk_id))
                    if chunk is None:
                        chunk = chunks_by_id.get(chunk_id)
                    if chunk is None:
                        continue
                    identity = chunk_identity(chunk)
                    keyword_score = keyword_scores.get(identity)
                    if keyword_score is None:
                        continue
                    if identity in {chunk_identity(item) for item in initial}:
                        continue
                    if identity not in graph_candidates:
                        expanded = chunk.copy()
                        expanded["graph_expanded"] = True
                        expanded["graph_distance"] = distance
                        expanded["graph_keyword_score"] = keyword_score
                        graph_candidates[identity] = expanded
                        graph_distances[identity] = distance
                    elif distance < graph_distances[identity]:
                        graph_distances[identity] = distance
                        graph_candidates[identity]["graph_distance"] = distance

        graph_ranked = sorted(
            graph_candidates.values(),
            key=lambda chunk: (
                chunk.get("graph_distance", depth + 1),
                -chunk.get("graph_keyword_score", 0.0),
                -chunk.get("rrf_score", 0.0),
                chunk_identity(chunk),
            ),
        )

        ranked = initial + graph_ranked
        return select_context(
            ranked,
            top_k=top_k,
            max_context_chars=self.max_context_chars,
            reserve_graph_slots=self.reserve_graph_slots,
        )

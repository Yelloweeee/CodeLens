from app.retrieval.chunk_identity import chunk_identity


def select_context(
    chunks: list[dict],
    top_k: int = 5,
    max_context_chars: int = 12000,
    reserve_graph_slots: int = 0,
) -> list[dict]:
    """Select whole chunks within a code-only character budget."""
    if top_k <= 0 or max_context_chars < 0:
        return []

    unique_chunks = []
    seen: set[str] = set()
    for chunk in chunks:
        identity = chunk_identity(chunk)
        if identity in seen:
            continue
        seen.add(identity)
        unique_chunks.append(chunk)

    hybrid_chunks = [
        chunk for chunk in unique_chunks
        if not chunk.get("graph_expanded")
    ]
    graph_chunks = [
        chunk for chunk in unique_chunks
        if chunk.get("graph_expanded")
    ]

    selected = []
    selected_ids: set[str] = set()
    used_chars = 0

    def add_fitting(candidates: list[dict], limit: int) -> None:
        nonlocal used_chars
        for chunk in candidates:
            if len(selected) >= limit:
                break
            identity = chunk_identity(chunk)
            if identity in selected_ids:
                continue
            code = str(chunk.get("code", chunk.get("document", "")))
            if used_chars + len(code) > max_context_chars:
                continue
            selected.append(chunk)
            selected_ids.add(identity)
            used_chars += len(code)

    reserve = min(max(0, reserve_graph_slots), 1, top_k)
    if reserve and graph_chunks:
        hybrid_limit = top_k - reserve
        add_fitting(hybrid_chunks, hybrid_limit)
        graph_start = len(selected)
        add_fitting(graph_chunks, graph_start + reserve)
        if len(selected) == graph_start:
            add_fitting(hybrid_chunks, top_k)
    else:
        add_fitting(hybrid_chunks, top_k)
        add_fitting(graph_chunks, top_k)

    return selected

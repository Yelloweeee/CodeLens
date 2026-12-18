def chunk_identity(chunk: dict) -> str:
    chunk_id = chunk.get("chunk_id")
    if chunk_id:
        return str(chunk_id)

    metadata = chunk.get("metadata") or chunk
    metadata_chunk_id = metadata.get("chunk_id")
    if metadata_chunk_id:
        return str(metadata_chunk_id)
    subchunk = metadata.get("subchunk_index")
    subchunk_part = f":subchunk={subchunk}" if subchunk is not None else ""
    name = metadata.get("qualified_name", metadata.get("name", ""))
    return (
        f"{metadata.get('file_path', '')}:"
        f"{metadata.get('start_line', '')}:"
        f"{metadata.get('end_line', '')}:"
        f"{name}{subchunk_part}"
    )

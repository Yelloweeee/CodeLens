import chromadb


class CodeVectorStore:

    def __init__(self, repo_id: str):
        self.client = chromadb.PersistentClient(
            path="chroma_db"
        )

        self.collection = self.client.get_or_create_collection(
            name=repo_id,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        replace: bool = True,
    ) -> None:
        if not chunks:
            if replace:
                self.collection.delete()
            return

        ids = [
            f"chunk_{i}"
            for i in range(len(chunks))
        ]

        documents = [
            chunk["code"]
            for chunk in chunks
        ]

        metadatas = [
            {
                "name": chunk["name"],
                "type": chunk["type"],
                "file_path": chunk["file_path"],
                "start_line": chunk["start_line"],
                "end_line": chunk["end_line"],
                "parent_class": chunk.get("parent_class"),
                "subchunk_index": chunk.get("subchunk_index"),
                "total_subchunks": chunk.get("total_subchunks"),
            }
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        if replace:
            existing = self.collection.get(include=[])
            obsolete = [
                chunk_id
                for chunk_id in existing["ids"]
                if chunk_id not in set(ids)
            ]
            if obsolete:
                self.collection.delete(ids=obsolete)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> dict:

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(
                top_k,
                self.collection.count(),
            ),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

    def get_chunks(self) -> list[dict]:
        if self.collection.count() == 0:
            return []

        results = self.collection.get(
            include=["documents", "metadatas"]
        )

        chunks = []
        for chunk_id, document, metadata in zip(
            results["ids"],
            results["documents"],
            results["metadatas"],
        ):
            chunks.append({
                "chunk_id": chunk_id,
                "code": document,
                "metadata": metadata,
            })

        return chunks

    def migrate_from(self, legacy_repo_id: str) -> bool:
        if self.collection.count() > 0:
            return False
        try:
            legacy = self.client.get_collection(
                name=legacy_repo_id,
                embedding_function=None,
            )
        except Exception:
            return False
        if legacy.count() == 0:
            return False
        results = legacy.get(
            include=["documents", "metadatas", "embeddings"],
        )
        if not results["ids"]:
            return False
        self.collection.upsert(
            ids=results["ids"],
            documents=results["documents"],
            metadatas=results["metadatas"],
            embeddings=results["embeddings"],
        )
        return True
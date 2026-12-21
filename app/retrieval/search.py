from app.indexing.embeddings import EmbeddingGenerator
from app.indexing.vector_store import CodeVectorStore


class CodeRetriever:

    def __init__(self, repo_id: str):
        self.embedding_generator = EmbeddingGenerator()

        self.vector_store = CodeVectorStore(
            repo_id
        )

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
    ) -> list[dict]:

        query_embedding = (
            self.embedding_generator.embed_query(
                question
            )
        )

        results = self.vector_store.search(
            query_embedding,
            top_k,
        )

        retrieved_chunks = []

        if not results["documents"]:
            return retrieved_chunks

        ids = results.get("ids", [[]])[0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for index, (document, metadata, distance) in enumerate(zip(
            documents,
            metadatas,
            distances,
        )):
            chunk = {
                "code": document,
                "metadata": metadata,
                "distance": distance,
            }
            if index < len(ids) and ids[index]:
                chunk["chunk_id"] = str(ids[index])
            retrieved_chunks.append(chunk)

        return retrieved_chunks
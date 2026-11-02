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

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances,
        ):
            retrieved_chunks.append(
                {
                    "code": document,
                    "metadata": metadata,
                    "distance": distance,
                }
            )

        return retrieved_chunks
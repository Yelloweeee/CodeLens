# from app.ingestion.index_repository import index_repository


# result = index_repository(
#     "https://github.com/pallets/flask"
# )

# print(result)

from app.retrieval.search import CodeRetriever


retriever = CodeRetriever("flask")

results = retriever.retrieve(
    "How does the application handle HTTP requests?",
    top_k=5,
)

for result in results:
    metadata = result["metadata"]

    print("\nFile:", metadata["file_path"])
    print(
        "Lines:",
        metadata["start_line"],
        "-",
        metadata["end_line"],
    )
    print("Distance:", result["distance"])
    print(result["code"][:500])
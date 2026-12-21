from app.indexing.vector_store import CodeVectorStore

store = CodeVectorStore("flask")

results = store.collection.get(
    include=["metadatas", "documents"]
)

for metadata, document in zip(
    results["metadatas"],
    results["documents"]
):
    if "auth.py" in metadata.get("file_path", ""):
        print("\n-----------------------------")
        print("Name:", metadata["name"])
        print("Type:", metadata["type"])
        print("File:", metadata["file_path"])
        print(
            "Lines:",
            metadata["start_line"],
            "-",
            metadata["end_line"]
        )
        print("Code:\n", document)
from app.indexing.vector_store import CodeVectorStore


class FakeCollection:
    def __init__(self) -> None:
        self.ids = ["chunk_0", "chunk_1", "chunk_2"]
        self.deleted = []

    def delete(self, ids=None) -> None:
        if ids is None:
            self.ids = []
        else:
            self.deleted.extend(ids)
            self.ids = [item for item in self.ids if item not in ids]

    def upsert(self, ids, documents, embeddings, metadatas) -> None:
        for item in ids:
            if item not in self.ids:
                self.ids.append(item)

    def get(self, include=None):
        return {"ids": list(self.ids)}

    def count(self):
        return len(self.ids)


class FakeClient:
    def __init__(self, collection) -> None:
        self.collection = collection

    def get_or_create_collection(self, **kwargs):
        return self.collection


def test_replacing_chunks_removes_obsolete_ids(monkeypatch) -> None:
    collection = FakeCollection()
    monkeypatch.setattr(
        "app.indexing.vector_store.chromadb.PersistentClient",
        lambda **kwargs: FakeClient(collection),
    )
    store = CodeVectorStore("repo-id")

    store.add_chunks(
        [
            {"name": "a", "type": "function", "file_path": "a.py",
             "start_line": 1, "end_line": 2, "code": "def a(): pass",
             "embedding_text": "def a(): pass"},
            {"name": "b", "type": "function", "file_path": "b.py",
             "start_line": 1, "end_line": 2, "code": "def b(): pass",
             "embedding_text": "def b(): pass"},
        ],
        [[0.1], [0.2]],
        replace=True,
    )

    assert collection.deleted == ["chunk_2"]

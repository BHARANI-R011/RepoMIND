"""Unit tests for ChromaStore incremental sync and stale chunk pruning."""

import numpy as np

from vectordb.store import ChromaStore


class _FakeCollection:
    def __init__(self):
        self.rows: dict[str, dict] = {}

    def count(self) -> int:
        return len(self.rows)

    def get(self, include=None):
        ids = list(self.rows.keys())
        return {
            "ids": ids,
            "documents": [self.rows[i]["doc"] for i in ids],
            "metadatas": [self.rows[i]["meta"] for i in ids],
        }

    def upsert(self, ids, documents, metadatas, embeddings):
        for cid, doc, meta in zip(ids, documents, metadatas):
            self.rows[cid] = {"doc": doc, "meta": meta}

    def delete(self, ids):
        for cid in ids:
            self.rows.pop(cid, None)


def _make_store() -> ChromaStore:
    store = object.__new__(ChromaStore)
    store.collection = _FakeCollection()
    return store


def test_incremental_sync_skips_unchanged_and_prunes_stale():
    store = _make_store()
    initial = [
        {"chunk_id": "c1", "code": "def a(): return 1", "file": "a.py", "name": "a", "language": "python", "type": "function", "start_line": 1, "end_line": 1},
        {"chunk_id": "c2", "code": "def b(): return 2", "file": "b.py", "name": "b", "language": "python", "type": "function", "start_line": 1, "end_line": 1},
    ]
    store.add_chunks(initial, np.zeros((2, 4), dtype=np.float32))
    assert store.count() == 2

    # c1 unchanged, c2 modified, c3 added, and pretend c2_old was removed:
    updated = [
        {"chunk_id": "c1", "code": "def a(): return 1", "file": "a.py", "name": "a", "language": "python", "type": "function", "start_line": 1, "end_line": 1},
        {"chunk_id": "c3", "code": "def c(): return 3", "file": "c.py", "name": "c", "language": "python", "type": "function", "start_line": 1, "end_line": 1},
    ]
    to_upsert, stale_ids = store.plan_incremental_sync(updated)

    assert [c["chunk_id"] for c in to_upsert] == ["c3"]
    assert stale_ids == ["c2"]

    store.delete_ids(stale_ids)
    store.add_chunks(to_upsert, np.zeros((1, 4), dtype=np.float32))
    assert store.count() == 2
    assert set(store.collection.rows.keys()) == {"c1", "c3"}

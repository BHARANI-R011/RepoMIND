import hashlib
import chromadb
import numpy as np
from pathlib import Path

from chunking.ast_chunker import chunk_repository
from embeddings.embedder import CodeEmbedder


CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "code_chunks"


class ChromaStore:
    """Persistent Chroma vector store for RepoMIND."""

    def __init__(
        self,
        persist_path: str = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        reset: bool = False,
    ):
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            f"[INFO] Opening Chroma database: "
            f"{self.persist_path}"
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_path)
        )

        # Clean old test data when requested.
        if reset:
            try:
                self.client.delete_collection(
                    name=collection_name
                )
                print(
                    f"[INFO] Removed old collection: "
                    f"{collection_name}"
                )
            except Exception:
                print(
                    "[INFO] No existing collection "
                    "to remove."
                )

        self.collection = (
            self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        )

        print(
            f"[INFO] Collection: "
            f"{collection_name}"
        )

    @staticmethod
    def chunk_content_hash(chunk: dict) -> str:
        """Compute a short deterministic hash of chunk source text."""
        code = str(chunk.get("code", ""))
        return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def metadata_from_chunk(chunk: dict) -> dict:
        """Convert chunk metadata to Chroma-compatible values."""

        return {
            "language": str(
                chunk.get("language", "")
            ),
            "type": str(
                chunk.get("type", "")
            ),
            "name": str(
                chunk.get("name", "")
            ),
            "class_name": str(
                chunk.get("class_name") or ""
            ),
            "file": str(
                chunk.get("file", "")
            ),
            "start_line": int(
                chunk.get("start_line", 0)
            ),
            "end_line": int(
                chunk.get("end_line", 0)
            ),
            "content_hash": ChromaStore.chunk_content_hash(chunk),
        }

    def plan_incremental_sync(
        self,
        chunks: list[dict],
    ) -> tuple[list[dict], list[str]]:
        """Diff incoming chunks against stored hashes; return (to_upsert, stale_ids)."""
        existing = self.collection.get(include=["metadatas"])
        existing_ids = existing.get("ids") or []
        existing_metas = existing.get("metadatas") or [{} for _ in existing_ids]
        stored_hashes = {
            str(cid): (meta or {}).get("content_hash")
            for cid, meta in zip(existing_ids, existing_metas)
        }

        current_ids = {str(chunk["chunk_id"]) for chunk in chunks}
        to_upsert = [
            chunk
            for chunk in chunks
            if stored_hashes.get(str(chunk["chunk_id"])) != self.chunk_content_hash(chunk)
        ]
        stale_ids = [cid for cid in stored_hashes if cid not in current_ids]
        return to_upsert, stale_ids

    def delete_ids(self, ids: list[str], batch_size: int = 500) -> int:
        """Delete stale chunk IDs from ChromaDB in batches."""
        if not ids:
            return 0
        for start in range(0, len(ids), batch_size):
            self.collection.delete(ids=ids[start:start + batch_size])
        return len(ids)

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: np.ndarray,
        batch_size: int = 500,
    ) -> None:
        """Store code chunks, embeddings and metadata in safe batches."""

        if not chunks:
            raise ValueError(
                "No chunks were provided."
            )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings "
                "must be identical."
            )

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        ids = [
            str(chunk["chunk_id"])
            for chunk in chunks
        ]

        documents = [
            str(chunk.get("code", ""))
            for chunk in chunks
        ]

        metadatas = [
            self.metadata_from_chunk(chunk)
            for chunk in chunks
        ]

        vectors = embeddings.astype(
            np.float32
        ).tolist()

        print(
            f"[INFO] Storing {len(chunks)} chunks..."
        )

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=vectors[start:end],
            )

        print(
            f"[SUCCESS] Stored "
            f"{len(chunks)} chunks."
        )

    def count(self) -> int:
        """Return number of stored chunks."""
        return self.collection.count()

    @staticmethod
    def list_collections(persist_path: str = CHROMA_PATH) -> list[str]:
        """Return names of all non-empty collections in the Chroma store."""
        path = Path(persist_path)
        if not path.exists():
            return []
        client = chromadb.PersistentClient(path=str(path))
        collections = client.list_collections()
        names = []
        for col in collections:
            name = col if isinstance(col, str) else getattr(col, "name", str(col))
            try:
                col_obj = client.get_collection(name=name) if isinstance(col, str) else col
                if col_obj.count() > 0:
                    names.append(name)
            except Exception:
                names.append(name)
        return sorted(names)

    def search(
      self,
      query_embedding: np.ndarray,
      n_results: int = 5,
      where: dict | None = None,
  ) -> dict:
      """Search the vector database with optional metadata filters."""

      if query_embedding.ndim == 1:
          query_embedding = query_embedding.reshape(1, -1)

      total = self.count()
      if total <= 0 or n_results <= 0:
          return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

      search_args = {
          "query_embeddings": query_embedding.astype(
              np.float32
          ).tolist(),
          "n_results": min(n_results, total),
      }

      if where:
          search_args["where"] = where

      return self.collection.query(**search_args)


def main():
    print("RepoMIND Chroma Vector Store")
    print("=" * 40)

    repo_path = input(
        "Enter repository path: "
    ).strip()

    if not repo_path:
        print("[ERROR] Repository path cannot be empty.")
        return

    try:
        # ---------------------------------------
        # 1. Create AST-based code chunks
        # ---------------------------------------
        print("\n[1/4] Creating code chunks...")

        chunks = chunk_repository(repo_path)

        print(
            f"[SUCCESS] Found "
            f"{len(chunks)} code chunks."
        )

        if not chunks:
            print(
                "[ERROR] No Python or Java "
                "code chunks found."
            )
            return

        # ---------------------------------------
        # 2. Create embeddings
        # ---------------------------------------
        print("\n[2/4] Creating embeddings...")

        embedder = CodeEmbedder()

        embeddings = embedder.embed_chunks(
            chunks,
            batch_size=32
        )

        print(
            f"[SUCCESS] Embeddings shape: "
            f"{embeddings.shape}"
        )

        # ---------------------------------------
        # 3. Store in Chroma
        # ---------------------------------------
        print("\n[3/4] Storing in Chroma...")

        store = ChromaStore(
            reset=True
        )

        store.add_chunks(
            chunks,
            embeddings
        )

        print(
            f"[SUCCESS] Chroma count: "
            f"{store.count()}"
        )

        # ---------------------------------------
        # 4. Test semantic search
        # ---------------------------------------
        print("\n[4/4] Testing vector search...")

        query = (
            "How does this repository "
            "handle HTTP requests?"
        )

        print(
            f"[INFO] Query: {query}"
        )

        query_embedding = embedder.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        results = store.search(
            query_embedding,
            n_results=5,
        )

        print(
            "\n[SUCCESS] Search completed."
        )

        if not results.get("documents"):
            print(
                "[WARNING] No search results."
            )
            return

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for index, document in enumerate(
            documents
        ):
            metadata = metadatas[index]
            distance = distances[index]

            print(
                f"\n--- Result {index + 1} ---"
            )

            print(
                f"File: "
                f"{metadata.get('file', '')}"
            )

            print(
                f"Type: "
                f"{metadata.get('type', '')}"
            )

            print(
                f"Name: "
                f"{metadata.get('name', '')}"
            )

            print(
                f"Class: "
                f"{metadata.get('class_name', '')}"
            )

            print(
                f"Lines: "
                f"{metadata.get('start_line', '')}-"
                f"{metadata.get('end_line', '')}"
            )

            print(
                f"Distance: {distance}"
            )

            preview = document[:500]

            print(
                f"Code preview:\n{preview}"
            )

        print(
            "\n" + "=" * 40
        )

        print(
            "[SUCCESS] Phase 1 vector indexing "
            "component is working."
        )

        print(
            f"[SUCCESS] Repository chunks: "
            f"{len(chunks)}"
        )

        print(
            f"[SUCCESS] Stored in Chroma: "
            f"{store.count()}"
        )

    except Exception as exc:
        print(
            f"\n[ERROR] {type(exc).__name__}: {exc}"
        )


if __name__ == "__main__":
    main()
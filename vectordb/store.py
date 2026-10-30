import chromadb
import numpy as np
from pathlib import Path

from chunking.ast_chunker import chunk_repository
from embeddings.embedder import CodeEmbedder


CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "code_chunks"


class ChromaStore:
    """Persistent Chroma vector store for CodeRAG."""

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
                name=collection_name
            )
        )

        print(
            f"[INFO] Collection: "
            f"{collection_name}"
        )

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
        }

    def add_chunks(
        self,
        chunks: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        """Store code chunks, embeddings and metadata."""

        if not chunks:
            raise ValueError(
                "No chunks were provided."
            )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings "
                "must be identical."
            )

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

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors,
        )

        print(
            f"[SUCCESS] Stored "
            f"{len(chunks)} chunks."
        )

    def count(self) -> int:
        """Return number of stored chunks."""
        return self.collection.count()

    def search(
        self,
        query_embedding: np.ndarray,
        n_results: int = 5,
    ) -> dict:
        """Search the vector database."""

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(
                1,
                -1
            )

        return self.collection.query(
            query_embeddings=query_embedding.astype(
                np.float32
            ).tolist(),
            n_results=n_results,
        )


def main():
    print("CodeRAG Chroma Vector Store")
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
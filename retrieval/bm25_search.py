import re
from typing import Any

from rank_bm25 import BM25Okapi


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PART_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+"
)


def tokenize(text: str) -> list[str]:
    """Extract searchable words and code identifiers."""
    tokens = []

    for value in _TOKEN_RE.findall(text):
        lowered = value.lower()
        tokens.append(lowered)

        # Split names such as HTTPAdapter and to_native_string.
        parts = _PART_RE.findall(value.replace("_", " "))

        tokens.extend(
            part.lower()
            for part in parts
            if len(part) > 1 and part.lower() != lowered
        )

    return tokens


class BM25CodeSearch:
    """Keyword search over code chunks stored in ChromaDB."""

    def __init__(self, collection: Any):
        self.refresh(collection)

    def refresh(self, collection: Any) -> None:
        """Build or rebuild the in-memory BM25 index from a Chroma collection."""
        records = collection.get(
            include=["documents", "metadatas"]
        )

        self.ids = records.get("ids") or []
        self.documents = records.get("documents") or []
        self.metadatas = (
            records.get("metadatas")
            or [{} for _ in self.ids]
        )

        if not self.ids or not self.documents:
            raise ValueError("No code chunks found in ChromaDB.")

        # Tokenize every stored code chunk together with key metadata fields
        # so queries referencing file paths, class names, or symbol names match.
        self.corpus = [
            tokenize(
                " ".join(
                    part
                    for part in (
                        str((metadata or {}).get("file") or ""),
                        str((metadata or {}).get("class_name") or ""),
                        str((metadata or {}).get("name") or ""),
                        str(document or ""),
                    )
                    if part
                )
            )
            for document, metadata in zip(self.documents, self.metadatas)
        ]

        if not any(self.corpus):
            raise ValueError("No searchable code terms found.")

        # Build the BM25 keyword index.
        self.bm25 = BM25Okapi(self.corpus)

        print(
            f"[INFO] BM25 indexed {len(self.documents)} "
            "code chunks."
        )

    def search(
        self,
        query: str,
        n_results: int = 5,
        where: dict | None = None,
    ) -> list[dict[str, Any]]:

        query_tokens = tokenize(query.strip())

        if not query_tokens:
            return []

        # Apply metadata filters before ranking.
        filters = where or {}

        candidate_indices = [
            index
            for index, metadata in enumerate(self.metadatas)
            if all(
                metadata.get(key) == value
                for key, value in filters.items()
            )
        ]

        if not candidate_indices:
            return []

        # Check whether query words exist in filtered chunks.
        query_token_set = set(query_tokens)
        if not any(
            query_token_set.intersection(self.corpus[index])
            for index in candidate_indices
        ):
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Rank only the filtered candidates.
        ranked_indices = sorted(
            candidate_indices,
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results = []

        for index in ranked_indices[:max(1, n_results)]:
            results.append({
                "chunk_id": str(self.ids[index]),
                "code": self.documents[index] or "",
                "metadata": (
                    self.metadatas[index]
                    if index < len(self.metadatas)
                    else {}
                ) or {},
                "bm25_score": float(scores[index]),
                "match_type": "bm25",
            })

        return results
import re
from typing import Any

from embeddings.embedder import CodeEmbedder
from vectordb.store import ChromaStore
from retrieval.bm25_search import BM25CodeSearch


# Words that are unlikely to be source-code symbols when used in natural-language
# questions. Keeping these out of exact-name lookups reduces accidental matches.
_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "answer", "are",
    "as", "at", "based", "be", "brief", "by", "can", "cite", "class",
    "code", "describe", "detail", "does", "explain", "file", "find", "for",
    "from", "give", "how", "i", "implements", "implement", "in", "include",
    "is", "it", "its", "location", "main", "me", "method", "methods", "of",
    "on", "or", "path", "please", "question", "repository", "response", "show",
    "source", "step", "steps", "the", "this", "to", "under", "use", "what",
    "where", "which", "with", "word", "would", "you", "your", "defined",
    "definition", "function", "functions", "named", "called", "implemented",
}

_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


class CodeRetriever:
    """Hybrid code retrieval using semantic similarity and exact symbol metadata."""

    def __init__(
        self,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "code_chunks",
    ):
        print("[INFO] Initializing CodeRAG Retriever...")

        self.embedder = CodeEmbedder()
        self.store = ChromaStore(
            persist_path=chroma_path,
            collection_name=collection_name,
            reset=False,
        )
        count = self.store.count()
        print(f"[INFO] Chroma contains {count} code chunks.")

        if count == 0:
            raise RuntimeError(
                "Chroma database is empty. Run the GitHub indexing pipeline first."
            )

        self.bm25 = BM25CodeSearch(self.store.collection)

    @staticmethod
    def _result(
        chunk_id: str,
        document: str,
        metadata: dict[str, Any] | None,
        distance: float,
        match_type: str,
    ) -> dict[str, Any]:
        return {
            "chunk_id": str(chunk_id),
            "code": document or "",
            "metadata": metadata or {},
            "distance": float(distance),
            "match_type": match_type,
        }

    def _get_by_metadata(self, where: dict[str, Any], match_type: str) -> list[dict[str, Any]]:
        """Fetch records by exact Chroma metadata without embedding similarity."""
        try:
            rows = self.store.collection.get(
                where=where,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            print(f"[WARNING] Exact metadata lookup failed for {where}: {exc}")
            return []

        ids = rows.get("ids") or []
        documents = rows.get("documents") or [""] * len(ids)
        metadatas = rows.get("metadatas") or [{}] * len(ids)

        found = []
        for index, chunk_id in enumerate(ids):
            found.append(
                self._result(
                    chunk_id=chunk_id,
                    document=documents[index] if index < len(documents) else "",
                    metadata=metadatas[index] if index < len(metadatas) else {},
                    distance=-1.0 if match_type == "exact_symbol" else -0.5,
                    match_type=match_type,
                )
            )
        return found

    @staticmethod
    def _symbol_candidates(query: str) -> list[str]:
        """Find likely source identifiers without treating normal prose as symbols.

        Supported patterns include snake_case (``handle_401``), PascalCase or
        acronym-containing names (``HTTPDigestAuth``), and lower camelCase
        (``getThing``). Plain natural-language words are not emitted.
        """
        symbols: list[str] = []
        seen: set[str] = set()

        for token in _IDENTIFIER_RE.findall(query):
            lowered = token.lower()
            has_underscore = "_" in token
            has_digit = any(char.isdigit() for char in token)
            has_internal_capitals = (
                token[:1].isupper()
                and any(char.isupper() for char in token[1:])
            )
            has_camel_case_boundary = re.search(r"[a-z0-9][A-Z]", token) is not None

            looks_like_symbol = (
                has_underscore
                or has_digit
                or has_internal_capitals
                or has_camel_case_boundary
            )

            if (
                looks_like_symbol
                and lowered not in _STOPWORDS
                and token not in seen
                and len(token) > 1
            ):
                symbols.append(token)
                seen.add(token)

        return symbols

    @staticmethod
    def _query_terms(query: str) -> set[str]:
        return {
            word.lower()
            for word in _WORD_RE.findall(query)
            if word.lower() not in _STOPWORDS and len(word) > 1
        }

    @staticmethod
    def _member_rank(result: dict[str, Any], query_terms: set[str]) -> tuple[int, int, int, str]:
        """Prefer methods whose names fit the question and likely core methods."""
        metadata = result.get("metadata") or {}
        name = str(metadata.get("name") or "")
        name_terms = {word.lower() for word in _WORD_RE.findall(name)}
        overlap = len(name_terms & query_terms)

        # General naming heuristics: handlers/builders/processors are often public
        # entry points; __call__ is often the main invocation method. Longer methods
        # rank above tiny helper routines when no identifier overlap is available.
        lower_name = name.lower()
        core_prefixes = (
            "handle_", "build_", "process_", "parse_", "execute_", "run_",
            "load_", "save_", "create_", "request_", "send_", "fetch_", "dispatch_",
        )
        if lower_name == "__call__" or lower_name.startswith(core_prefixes):
            category = 0
        elif name.startswith("__"):
            category = 2
        else:
            category = 1

        start = int(metadata.get("start_line") or 0)
        end = int(metadata.get("end_line") or start)
        span = max(0, end - start + 1)
        return (-overlap, category, -span, name.lower())

    def retrieve(self, query: str, n_results: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant code, boosting exact class and method-name matches."""
        query = query.strip()
        if not query:
            raise ValueError("Question cannot be empty.")

        print(f"\n[INFO] Searching: {query}")

        # Semantic search returns a wider candidate pool; exact symbol lookups below
        # can then promote a symbol that semantic ranking alone might miss.
        query_embedding = self.embedder.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        semantic_count = max(n_results * 4, 16)
        semantic_rows = self.store.search(query_embedding, n_results=semantic_count)

        documents = (semantic_rows.get("documents") or [[]])[0]
        metadatas = (semantic_rows.get("metadatas") or [[]])[0]
        distances = (semantic_rows.get("distances") or [[]])[0]
        ids = (semantic_rows.get("ids") or [[]])[0]

        semantic_results = []
        for index, document in enumerate(documents):
            semantic_results.append(
                self._result(
                    chunk_id=ids[index],
                    document=document,
                    metadata=metadatas[index] if index < len(metadatas) else {},
                    distance=distances[index] if index < len(distances) else 1.0,
                    match_type="semantic",
                )
            )
        bm25 = getattr(self, "bm25", None)
        bm25_results = bm25.search(query, n_results=semantic_count) if bm25 is not None else []
        if bm25_results:
            print(f"[INFO] BM25 candidates: {len(bm25_results)}")

        # Combine semantic and BM25 rankings using RRF if BM25 is available.
        ranking_candidates: list[dict[str, Any]] = []
        if bm25_results:
            rrf_scores: dict[str, float] = {}
            rrf_records: dict[str, dict[str, Any]] = {}

            for candidate_list in (semantic_results, bm25_results):
                for rank, record in enumerate(candidate_list, start=1):
                    chunk_id = str(record["chunk_id"])
                    rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
                    if chunk_id not in rrf_records or record.get("match_type") == "semantic":
                        rrf_records[chunk_id] = dict(record)

            for chunk_id, score in sorted(
                rrf_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                record = dict(rrf_records[chunk_id])
                record["rrf_score"] = score
                ranking_candidates.append(record)

            print(f"[INFO] Hybrid fusion candidates: {len(ranking_candidates)}")
        else:
            ranking_candidates = list(semantic_results)

        symbols = self._symbol_candidates(query)
        exact_results: list[dict[str, Any]] = []
        class_symbols: list[str] = []

        for symbol in symbols:
            named_records = self._get_by_metadata({"name": symbol}, "exact_symbol")
            for record in named_records:
                exact_results.append(record)
                metadata = record.get("metadata") or {}
                if str(metadata.get("type", "")).lower() in {"class", "interface", "enum"}:
                    class_symbols.append(symbol)

        related_members: list[dict[str, Any]] = []
        query_terms = self._query_terms(query)
        for class_symbol in class_symbols:
            members = self._get_by_metadata({"class_name": class_symbol}, "related_class_member")
            methods = [
                item for item in members
                if str((item.get("metadata") or {}).get("type", "")).lower() in {"method", "function"}
            ]
            methods.sort(key=lambda item: self._member_rank(item, query_terms))
            related_members.extend(methods)

        # Keep exact symbol matches first, then interleave related class members
        # with the best semantic candidates. This avoids filling the result limit
        # with methods from a large class and completely starving semantic search.
        limit = max(1, n_results)
        combined: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def add_if_new(record: dict[str, Any]) -> None:
            if len(combined) >= limit:
                return
            chunk_id = record.get("chunk_id")
            if chunk_id is None or chunk_id in seen_ids:
                return
            seen_ids.add(chunk_id)
            combined.append(record)

        # Exact symbol matches are the strongest evidence and remain first.
        for record in exact_results:
            add_if_new(record)
            if len(combined) >= limit:
                break

        related_index = 0
        candidate_index = 0

        while len(combined) < limit and (
            related_index < len(related_members)
            or candidate_index < len(ranking_candidates)
        ):
            # Round-robin: one related method, then one semantic/ranking candidate. Duplicate
            # chunk IDs are skipped, and the loop continues until the result budget
            # is filled or both candidate lists are exhausted.
            if related_index < len(related_members):
                add_if_new(related_members[related_index])
                related_index += 1

            if len(combined) >= limit:
                break

            if candidate_index < len(ranking_candidates):
                add_if_new(ranking_candidates[candidate_index])
                candidate_index += 1

        print(
            f"[INFO] Retrieval candidates: {len(semantic_results)} semantic, "
            f"{len(exact_results)} exact symbol, {len(related_members)} related class method(s)."
        )
        print(
            f"[INFO] Final mix: "
            f"{sum(r.get('match_type') == 'exact_symbol' for r in combined)} exact, "
            f"{sum(r.get('match_type') == 'related_class_member' for r in combined)} related, "
            f"{sum(r.get('match_type') in ('semantic', 'hybrid') for r in combined)} semantic/hybrid."
        )
        return combined

    @staticmethod
    def display_results(results: list[dict[str, Any]]) -> None:
        """Print retrieved results and their source locations."""
        if not results:
            print("\n[WARNING] No relevant code found.")
            return

        print(f"\n[SUCCESS] Retrieved {len(results)} results.")
        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata") or {}
            print("\n" + "=" * 70)
            print(f"Result #{index} ({result.get('match_type', 'unknown')} match)")
            print(f"File       : {metadata.get('file', '')}")
            print(f"Language   : {metadata.get('language', '')}")
            print(f"Type       : {metadata.get('type', '')}")
            print(f"Class      : {metadata.get('class_name', '')}")
            print(f"Name       : {metadata.get('name', '')}")
            print(
                f"Lines      : {metadata.get('start_line', '')}-"
                f"{metadata.get('end_line', '')}"
            )
            match_type = result.get("match_type", "unknown")

            if match_type == "hybrid":
                print(
                    f"RRF Score  : "
                    f"{result.get('rrf_score', 0.0):.6f}"
                )
            elif match_type == "semantic":
                print(
                    f"Distance   : "
                    f"{result.get('distance', 1.0):.4f}"
                )
            elif match_type == "bm25":
                print(
                    f"BM25 Score : "
                    f"{result.get('bm25_score', 0.0):.4f}"
                )
            else:
                print(f"Score      : N/A ({match_type})")
            print("\nCode:")
            print(result.get("code", "")[:1200])
        print("\n" + "=" * 70)


def main() -> None:
    print("CodeRAG Hybrid Retriever")
    print("=" * 70)
    try:
        retriever = CodeRetriever()
        print("\nAsk questions about the currently indexed repository.")
        print("Type 'exit' to quit.")

        while True:
            try:
                query = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[INFO] Retriever stopped.")
                break

            if query.lower() in {"exit", "quit"}:
                print("[INFO] Retriever stopped.")
                break
            if not query:
                print("[WARNING] Please enter a question.")
                continue

            try:
                results = retriever.retrieve(query, n_results=5)
                retriever.display_results(results)
            except Exception as exc:
                print(f"[ERROR] {type(exc).__name__}: {exc}")
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()

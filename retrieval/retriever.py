
import re
from typing import Any

from embeddings.embedder import CodeEmbedder
from vectordb.store import ChromaStore
from retrieval.bm25_search import BM25CodeSearch
from retrieval.reranker import CodeReranker


_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "answer",
    "are", "as", "at", "based", "be", "brief", "by", "can",
    "cite", "class", "code", "describe", "detail", "does",
    "explain", "file", "find", "for", "from", "give", "how",
    "i", "implements", "implement", "in", "include", "is",
    "it", "its", "location", "main", "me", "method", "methods",
    "of", "on", "or", "path", "please", "question", "repository",
    "response", "show", "source", "step", "steps", "the", "this",
    "to", "under", "use", "what", "where", "which", "with",
    "word", "would", "you", "your", "defined", "definition",
    "function", "functions", "named", "called", "implemented",
}

_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")


_GENERIC_LOWER_SYMBOLS = {
    "get", "set", "run", "save", "init", "post", "put", "add", "pop",
    "read", "load", "send", "open", "close", "test", "list", "copy",
    "keys", "items", "values", "update", "delete", "create", "build",
    "parse", "check", "clear", "reset", "start", "stop", "data", "name",
    "type", "value", "error", "state", "status", "result", "config",
}


_NON_PROD_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|bench(?:marks?)?|e2e|__tests__|fixtures?)/",
    re.I,
)
_TEST_QUERY_TERMS = {"test", "tests", "testing", "bench", "benchmark", "benchmarks", "e2e", "fixture", "fixtures", "spec"}


class CodeRetriever:
    """Code retrieval using semantic search, BM25, RRF and reranking."""

    def __init__(
        self,
        chroma_path: str = "data/chroma_db",
        collection_name: str = "code_chunks",
        reranker_batch_size: int = 2,
        embedder: CodeEmbedder | None = None,
    ):
        print("[INFO] Initializing RepoMIND Retriever...")

        # 1. Initialize semantic embedding model (reuse if supplied).
        self.embedder = embedder or CodeEmbedder()

        # 2. Connect to existing ChromaDB.
        self.store = ChromaStore(
            persist_path=chroma_path,
            collection_name=collection_name,
            reset=False,
        )

        count = self.store.count()

        print(f"[INFO] Chroma contains {count} code chunks.")

        if count == 0:
            raise RuntimeError(
                "Chroma database is empty. "
                "Run the GitHub indexing pipeline first."
            )

        # 3. Initialize BM25 keyword index.
        self.bm25 = BM25CodeSearch(
            self.store.collection
        )
        self._known_symbols = {
            str(meta.get("name"))
            for meta in self.bm25.metadatas
            if meta and meta.get("name")
        }

        # 4. Initialize cross-encoder reranker.
        self.reranker = CodeReranker(
            batch_size=reranker_batch_size,
            max_length=512,
        )

        print("[SUCCESS] Complete retrieval system initialized.")

    def refresh_bm25(self) -> None:
        """Rebuild the BM25 index and known-symbol set from the Chroma collection."""
        self.bm25 = BM25CodeSearch(self.store.collection)
        self._known_symbols = {
            str(meta.get("name"))
            for meta in self.bm25.metadatas
            if meta and meta.get("name")
        }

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

    @staticmethod
    def _combine_filters(
        where: dict[str, Any] | None,
        extra_filter: dict[str, Any],
    ) -> dict[str, Any]:
        """Combine user filters with exact lookup conditions."""

        if not where:
            return extra_filter

        # Flatten an existing $and to avoid unnecessary nesting.
        if "$and" in where and len(where) == 1:
            return {
                "$and": [
                    *where["$and"],
                    extra_filter,
                ]
            }

        return {
            "$and": [
                where,
                extra_filter,
            ]
        }

    @staticmethod
    def _bm25_filter(
        where: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Convert supported Chroma filters to BM25 equality filters."""

        if where is None:
            return None

        if not isinstance(where, dict):
            raise ValueError(
                "Metadata filter must be a dictionary."
            )

        if "$and" in where:

            if (
                len(where) != 1
                or not isinstance(where["$and"], list)
            ):
                raise ValueError(
                    "BM25 supports $and combinations of equality filters."
                )

            combined = {}

            for clause in where["$and"]:
                clause_filter = CodeRetriever._bm25_filter(
                    clause
                )

                if clause_filter:
                    for key, value in clause_filter.items():

                        if (
                            key in combined
                            and combined[key] != value
                        ):
                            raise ValueError(
                                f"Conflicting BM25 filter: {key}"
                            )

                        combined[key] = value

            return combined

        for key, value in where.items():

            if (
                not isinstance(key, str)
                or key.startswith("$")
                or isinstance(value, (dict, list))
            ):
                raise ValueError(
                    "BM25 currently supports simple equality "
                    "filters and $and combinations."
                )

        return dict(where)

    def _get_by_metadata(
        self,
        where: dict[str, Any],
        match_type: str,
    ) -> list[dict[str, Any]]:
        """Retrieve code chunks using exact Chroma metadata."""

        try:
            rows = self.store.collection.get(
                where=where,
                include=["documents", "metadatas"],
            )

        except Exception as exc:
            print(
                f"[WARNING] Metadata lookup failed: {exc}"
            )
            return []

        ids = rows.get("ids") or []
        documents = rows.get("documents") or [""] * len(ids)
        metadatas = rows.get("metadatas") or [{}] * len(ids)

        results = []

        for index, chunk_id in enumerate(ids):

            results.append(
                self._result(
                    chunk_id=chunk_id,
                    document=(
                        documents[index]
                        if index < len(documents)
                        else ""
                    ),
                    metadata=(
                        metadatas[index]
                        if index < len(metadatas)
                        else {}
                    ),
                    distance=(
                        -1.0
                        if match_type == "exact_symbol"
                        else -0.5
                    ),
                    match_type=match_type,
                )
            )

        return results

    @staticmethod
    def _symbol_candidates(query: str) -> list[str]:
        """Extract likely class and function identifiers."""

        symbols = []
        seen = set()

        for token in _IDENTIFIER_RE.findall(query):

            lowered = token.lower()

            has_underscore = "_" in token
            has_digit = any(
                char.isdigit()
                for char in token
            )

            has_internal_capitals = (
                token[:1].isupper()
                and any(
                    char.isupper()
                    for char in token[1:]
                )
            )

            has_camel_case_boundary = (
                re.search(r"[a-z0-9][A-Z]", token)
                is not None
            )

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

    def _match_indexed_symbols(self, query: str) -> list[str]:
        """Find exact symbol candidates from both heuristics and known index names."""
        symbols = self._symbol_candidates(query)
        known_symbols = getattr(self, "_known_symbols", None)
        if not known_symbols:
            return symbols

        seen = set(symbols)
        for token in _IDENTIFIER_RE.findall(query):
            lowered = token.lower()
            if (
                token in known_symbols
                and lowered not in _STOPWORDS
                and lowered not in _GENERIC_LOWER_SYMBOLS
                and token not in seen
                and len(token) > 1
            ):
                symbols.append(token)
                seen.add(token)
        return symbols

    def retrieve_by_location(
        self,
        file_hint: str,
        line: int,
    ) -> list[dict[str, Any]]:
        """Return chunks whose file matches `file_hint` and span encloses `line`."""
        normalized_hint = file_hint.replace("\\", "/").lstrip("./")
        if not normalized_hint or line < 1:
            return []

        try:
            rows = self.store.collection.get(include=["documents", "metadatas"])
        except TypeError:
            rows = self.store.collection.get(where={}, include=["documents", "metadatas"])
        except Exception:
            return []

        ids = rows.get("ids") or []
        documents = rows.get("documents") or [""] * len(ids)
        metadatas = rows.get("metadatas") or [{}] * len(ids)

        matches: list[tuple[int, dict[str, Any]]] = []
        for idx, chunk_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) else {}
            if not meta:
                continue
            file_path = str(meta.get("file") or "").replace("\\", "/")
            if not (
                file_path == normalized_hint
                or file_path.endswith("/" + normalized_hint)
                or file_path.endswith(normalized_hint)
            ):
                continue

            start_line = int(meta.get("start_line") or 0)
            end_line = int(meta.get("end_line") or 0)
            if start_line <= line <= end_line:
                span = max(1, end_line - start_line + 1)
                doc = documents[idx] if idx < len(documents) else ""
                matches.append((
                    span,
                    self._result(
                        chunk_id=chunk_id,
                        document=doc,
                        metadata=meta,
                        distance=-1.0,
                        match_type="exact_symbol",
                    ),
                ))

        # Prefer the narrowest enclosing AST node (e.g. method over outer class).
        matches.sort(key=lambda item: item[0])
        return [item[1] for item in matches]

    @staticmethod
    def _query_terms(query: str) -> set[str]:

        return {
            word.lower()
            for word in _WORD_RE.findall(query)
            if (
                word.lower() not in _STOPWORDS
                and len(word) > 1
            )
        }

    @staticmethod
    def _member_rank(
        result: dict[str, Any],
        query_terms: set[str],
    ) -> tuple[int, int, int, str]:
        """Rank related class methods using name relevance."""

        metadata = result.get("metadata") or {}

        name = str(metadata.get("name") or "")

        name_terms = {
            word.lower()
            for word in _WORD_RE.findall(name)
        }

        overlap = len(name_terms & query_terms)

        lower_name = name.lower()

        core_prefixes = (
            "handle_", "build_", "process_", "parse_",
            "execute_", "run_", "load_", "save_",
            "create_", "request_", "send_", "fetch_",
            "dispatch_",
        )

        if (
            lower_name == "__call__"
            or lower_name.startswith(core_prefixes)
        ):
            category = 0

        elif name.startswith("__"):
            category = 2

        else:
            category = 1

        start = int(metadata.get("start_line") or 0)
        end = int(metadata.get("end_line") or start)

        span = max(0, end - start + 1)

        return (
            -overlap,
            category,
            -span,
            name.lower(),
        )

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
        candidate_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve candidates using semantic search and BM25,
        combine them using RRF, and rerank using a cross-encoder.
        """

        query = query.strip()

        if not query:
            raise ValueError("Question cannot be empty.")

        if n_results < 1:
            raise ValueError(
                "n_results must be at least 1."
            )

        if candidate_k is not None and candidate_k < 1:
            raise ValueError(
                "candidate_k must be at least 1."
            )

        print(f"\n[INFO] Searching: {query}")

        # Determine how many candidates to retrieve.
        if candidate_k is None:
            candidate_k = max(n_results * 4, 20)

        desired_count = max(n_results, candidate_k)
        store_count = self.store.count() if hasattr(self.store, "count") else desired_count
        candidate_count = min(store_count, desired_count)

        # Convert filter for BM25.
        bm25_where = self._bm25_filter(where)

        # -------------------------------------------------
        # 1. Semantic retrieval
        # -------------------------------------------------

        query_embedding = self.embedder.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        if candidate_count > 0:
            search_kwargs: dict[str, Any] = {"n_results": candidate_count}
            if where is not None:
                search_kwargs["where"] = where

            semantic_rows = self.store.search(
                query_embedding,
                **search_kwargs,
            )
        else:
            semantic_rows = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        documents = (
            semantic_rows.get("documents") or [[]]
        )[0]

        metadatas = (
            semantic_rows.get("metadatas") or [[]]
        )[0]

        distances = (
            semantic_rows.get("distances") or [[]]
        )[0]

        ids = (
            semantic_rows.get("ids") or [[]]
        )[0]

        semantic_results = []

        for index, document in enumerate(documents):

            semantic_results.append(
                self._result(
                    chunk_id=ids[index],
                    document=document,
                    metadata=(
                        metadatas[index]
                        if index < len(metadatas)
                        else {}
                    ),
                    distance=(
                        distances[index]
                        if index < len(distances)
                        else 1.0
                    ),
                    match_type="semantic",
                )
            )

        print(
            f"[INFO] Semantic candidates: "
            f"{len(semantic_results)}"
        )

        # -------------------------------------------------
        # 2. BM25 keyword retrieval
        # -------------------------------------------------

        bm25 = getattr(self, "bm25", None)
        bm25_results = (
            bm25.search(
                query,
                n_results=candidate_count,
                where=bm25_where,
            )
            if bm25 is not None
            else []
        )

        if bm25_results:
            print(
                f"[INFO] BM25 candidates: "
                f"{len(bm25_results)}"
            )

        # -------------------------------------------------
        # 3. Reciprocal Rank Fusion
        # -------------------------------------------------

        ranking_candidates = []

        if bm25_results:

            rrf_scores: dict[str, float] = {}
            rrf_records: dict[str, dict[str, Any]] = {}

            for candidate_list in (
                semantic_results,
                bm25_results,
            ):

                for rank, record in enumerate(
                    candidate_list,
                    start=1,
                ):

                    chunk_id = str(
                        record["chunk_id"]
                    )

                    rrf_scores[chunk_id] = (
                        rrf_scores.get(chunk_id, 0.0)
                        + 1.0 / (60 + rank)
                    )

                    if (
                        chunk_id not in rrf_records
                        or record.get("match_type") == "semantic"
                    ):
                        rrf_records[chunk_id] = dict(record)

            for chunk_id, score in sorted(
                rrf_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            ):

                record = dict(
                    rrf_records[chunk_id]
                )

                record["rrf_score"] = score
                record["match_type"] = "hybrid"

                ranking_candidates.append(record)

            print(
                f"[INFO] Hybrid fusion candidates: "
                f"{len(ranking_candidates)}"
            )

        else:

            ranking_candidates = list(
                semantic_results
            )

            print(
                "[INFO] Using semantic results because "
                "BM25 returned no candidates."
            )

        # -------------------------------------------------
        # 4. Exact symbol lookup
        # -------------------------------------------------

        symbols = self._match_indexed_symbols(query)

        exact_results = []

        # Keep the queried class names so related methods
        # can still be found when the class itself is excluded
        # by a filter such as type="method".
        class_symbols = list(symbols)

        for symbol in symbols:

            exact_filter = self._combine_filters(
                where,
                {"name": symbol},
            )

            named_records = self._get_by_metadata(
                exact_filter,
                "exact_symbol",
            )

            for record in named_records:

                exact_results.append(record)

                metadata = record.get("metadata") or {}

                if str(
                    metadata.get("type", "")
                ).lower() in {
                    "class",
                    "interface",
                    "enum",
                }:

                    class_symbols.append(symbol)

        class_symbols = list(
            dict.fromkeys(class_symbols)
        )

        # -------------------------------------------------
        # 5. Related class-member retrieval
        # -------------------------------------------------

        related_members = []

        query_terms = self._query_terms(query)

        for class_symbol in class_symbols:

            member_filter = self._combine_filters(
                where,
                {"class_name": class_symbol},
            )

            members = self._get_by_metadata(
                member_filter,
                "related_class_member",
            )

            methods = [
                item
                for item in members
                if str(
                    (item.get("metadata") or {}).get("type", "")
                ).lower() in {
                    "method",
                    "function",
                }
            ]

            methods.sort(
                key=lambda item: self._member_rank(
                    item,
                    query_terms,
                )
            )

            related_members.extend(methods)

        # -------------------------------------------------
        # 6. Optional cross-encoder reranking & balanced fusion
        # -------------------------------------------------

        reranker = getattr(self, "reranker", None)
        rerank_cap = max(n_results * 4, 20)
        if reranker is not None:
            if exact_results:
                exact_results = reranker.rerank(
                    query=query,
                    candidates=exact_results[:rerank_cap],
                )
            if related_members:
                related_members = reranker.rerank(
                    query=query,
                    candidates=related_members[:rerank_cap],
                )
            if ranking_candidates:
                ranking_candidates = reranker.rerank(
                    query=query,
                    candidates=ranking_candidates[:rerank_cap],
                )

        # De-prioritize bench/test/fixture paths on general architectural queries
        # unless the user explicitly asks about tests or benchmarks.
        query_words = {w.lower() for w in _WORD_RE.findall(query)}
        if not (query_words & _TEST_QUERY_TERMS):
            def _is_non_prod(item: dict[str, Any]) -> bool:
                fpath = str((item.get("metadata") or {}).get("file") or "").replace("\\", "/")
                return bool(_NON_PROD_PATH_RE.search(fpath))

            if ranking_candidates:
                prod = [c for c in ranking_candidates if not _is_non_prod(c)]
                non_prod = [c for c in ranking_candidates if _is_non_prod(c)]
                ranking_candidates = [*prod, *non_prod]

        # Keep exact symbol matches first, then interleave related class members
        # with the best semantic/hybrid candidates so neither starves the other.
        limit = max(1, n_results)
        combined: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def add_if_new(record: dict[str, Any]) -> None:
            if len(combined) >= limit:
                return
            chunk_id = str(record.get("chunk_id") or "")
            if not chunk_id or chunk_id in seen_ids:
                return
            seen_ids.add(chunk_id)
            combined.append(dict(record))

        exact_cap = max(1, limit - 2) if (ranking_candidates and limit > 2) else limit
        for record in exact_results:
            if len(combined) >= exact_cap:
                break
            add_if_new(record)

        related_index = 0
        candidate_index = 0

        while len(combined) < limit and (
            related_index < len(related_members)
            or candidate_index < len(ranking_candidates)
        ):
            while related_index < len(related_members):
                candidate = related_members[related_index]
                related_index += 1
                before = len(combined)
                add_if_new(candidate)
                if len(combined) > before:
                    break

            if len(combined) >= limit:
                break

            while candidate_index < len(ranking_candidates):
                candidate = ranking_candidates[candidate_index]
                candidate_index += 1
                before = len(combined)
                add_if_new(candidate)
                if len(combined) > before:
                    break

        if not combined:
            print(
                "[WARNING] No retrieval candidates found."
            )
            return []

        print(
            f"[SUCCESS] Returned top "
            f"{len(combined)} results."
        )

        return combined

    @staticmethod
    def display_results(
        results: list[dict[str, Any]],
    ) -> None:
        """Display retrieved and reranked code chunks."""

        if not results:
            print(
                "\n[WARNING] No relevant code found."
            )
            return

        print(
            f"\n[SUCCESS] Retrieved {len(results)} results."
        )

        for index, result in enumerate(
            results,
            start=1,
        ):

            metadata = result.get("metadata") or {}

            print("\n" + "=" * 70)

            print(
                f"Result #{index} "
                f"({result.get('match_type', 'unknown')} match)"
            )

            print(
                f"File       : {metadata.get('file', '')}"
            )

            print(
                f"Language   : {metadata.get('language', '')}"
            )

            print(
                f"Type       : {metadata.get('type', '')}"
            )

            print(
                f"Class      : {metadata.get('class_name', '')}"
            )

            print(
                f"Name       : {metadata.get('name', '')}"
            )

            print(
                f"Lines      : "
                f"{metadata.get('start_line', '')}-"
                f"{metadata.get('end_line', '')}"
            )

            if "rerank_score" in result:

                print(
                    f"Rerank Score: "
                    f"{result['rerank_score']:.4f}"
                )

            if "rrf_score" in result:

                print(
                    f"RRF Score   : "
                    f"{result['rrf_score']:.6f}"
                )

            elif "bm25_score" in result:

                print(
                    f"BM25 Score  : "
                    f"{result['bm25_score']:.4f}"
                )

            elif "distance" in result:

                print(
                    f"Distance    : "
                    f"{result['distance']:.4f}"
                )

            print("\nCode:")

            print(
                result.get("code", "")[:1200]
            )

        print("\n" + "=" * 70)


def main() -> None:

    print("RepoMIND Advanced Retrieval")
    print("=" * 70)

    try:

        retriever = CodeRetriever()

        print(
            "\nAsk questions about your indexed repository."
        )

        print("Type 'exit' to quit.")

        while True:

            try:

                query = input(
                    "\nQuestion: "
                ).strip()

            except (EOFError, KeyboardInterrupt):

                print(
                    "\n[INFO] Retriever stopped."
                )

                break

            if query.lower() in {
                "exit",
                "quit",
            }:

                print(
                    "[INFO] Retriever stopped."
                )

                break

            if not query:

                print(
                    "[WARNING] Please enter a question."
                )

                continue

            try:

                results = retriever.retrieve(
                    query,
                    n_results=5,
                    candidate_k=20,
                )

                retriever.display_results(
                    results
                )

            except Exception as exc:

                print(
                    f"[ERROR] {type(exc).__name__}: {exc}"
                )

    except Exception as exc:

        print(
            f"[ERROR] {type(exc).__name__}: {exc}"
        )


if __name__ == "__main__":
    main()

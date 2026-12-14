import os
import numpy as np
import torch
from dotenv import load_dotenv

from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel

load_dotenv()

MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"


class TransformerSentenceEncoder:
    """Create embeddings without silently truncating long source-code chunks.

    Long inputs are tokenized without truncation and split into overlapping
    windows. Each input still returns one vector, preserving compatibility with
    RepoMIND's one-vector-per-Chroma-document schema.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_seq_length: int = 256,
        chunk_overlap: int = 32,
    ):
        if max_seq_length < 4:
            raise ValueError("max_seq_length must be at least 4 tokens.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[INFO] Embedding model: {model_name}")
        print(f"[INFO] Embedding device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # This class performs its own sliding-window splitting before any text
        # reaches the model. Raise the tokenizer's warning threshold for raw
        # long text so its generic >512-token warning does not misreport that
        # unsplit input is being sent to the model. The actual model inputs are
        # still checked against self.max_seq_length below.
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tokenizer_limit, int) and tokenizer_limit < 1_000_000:
            self.tokenizer.model_max_length = 1_000_000

        self.transformer = AutoModel.from_pretrained(model_name).to(self.device)
        self.transformer.eval()

        self.max_seq_length = int(max_seq_length)
        self.chunk_overlap = int(chunk_overlap)
        special_tokens = int(self.tokenizer.num_special_tokens_to_add(pair=False))
        self.content_window_size = self.max_seq_length - special_tokens
        if self.content_window_size < 1:
            raise ValueError("max_seq_length is too small for tokenizer special tokens.")
        if self.chunk_overlap >= self.content_window_size:
            raise ValueError(
                "chunk_overlap must be smaller than the content window size "
                f"({self.content_window_size})."
            )

        self.dimension = int(self.transformer.config.hidden_size)
        print(f"[INFO] Embedding dimension: {self.dimension}")
        print(
            f"[INFO] Long-input strategy: {self.content_window_size} content tokens "
            f"per window with {self.chunk_overlap}-token overlap."
        )

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def _add_special_tokens(self, token_ids: list[int]) -> list[int]:
        """Add the model's boundary tokens without relying on legacy APIs.

        Some installed tokenizer implementations no longer expose
        `build_inputs_with_special_tokens` or `prepare_for_model`. Most BERT-style
        tokenizers use CLS/content/SEP tokens as a safe fallback when the helper
        is unavailable.
        """
        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if callable(builder):
            return list(builder(list(token_ids)))

        cls_token_id = getattr(self.tokenizer, "cls_token_id", None)
        sep_token_id = getattr(self.tokenizer, "sep_token_id", None)
        if cls_token_id is not None and sep_token_id is not None:
            return [int(cls_token_id), *list(token_ids), int(sep_token_id)]

        raise RuntimeError(
            "This tokenizer does not expose build_inputs_with_special_tokens "
            "or both cls_token_id and sep_token_id. Add tokenizer-specific "
            "special-token handling before using this embedding model."
        )

    def _split_token_ids(self, token_ids: list[int]) -> list[tuple[list[int], int]]:
        """Return (window token IDs, newly-covered-token count) pairs."""
        token_ids = list(token_ids)
        if not token_ids:
            return [([], 1)]

        windows: list[tuple[list[int], int]] = []
        start = 0
        covered_until = 0
        total = len(token_ids)
        step = self.content_window_size - self.chunk_overlap

        while start < total:
            end = min(start + self.content_window_size, total)
            newly_covered = max(0, end - max(start, covered_until))
            windows.append((token_ids[start:end], max(1, newly_covered)))
            covered_until = max(covered_until, end)

            if end >= total:
                break
            start += step

        return windows

    @staticmethod
    def _mean_pool(outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        token_embeddings = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
        return (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    @torch.inference_mode()
    def encode(
        self,
        sentences,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ):
        """Encode all tokens using sliding windows; return one vector per input."""
        if isinstance(sentences, str):
            sentences = [sentences]
        sentences = list(sentences)

        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not sentences:
            empty = torch.empty((0, self.dimension), dtype=torch.float32)
            return empty.numpy() if convert_to_numpy else empty

        input_batches = range(0, len(sentences), batch_size)
        if show_progress_bar:
            input_batches = tqdm(
                input_batches,
                desc="Embedding inputs",
                total=(len(sentences) + batch_size - 1) // batch_size,
            )

        all_embeddings: list[torch.Tensor] = []

        for input_start in input_batches:
            input_batch = sentences[input_start:input_start + batch_size]
            prepared_windows: list[dict] = []
            window_owners: list[int] = []
            window_weights: list[float] = []

            for owner, sentence in enumerate(input_batch):
                # Crucial: tokenize with truncation disabled, then window IDs.
                # Tokenize into model subword tokens first, then create windows.
                # `prepare_for_model` is absent in some recent Transformers
                # tokenizer implementations. Using tokenize/convert/build APIs
                # also avoids warnings caused by encoding the entire long text
                # against the model's nominal 512-token limit before splitting.
                tokens = self.tokenizer.tokenize(str(sentence))
                token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
                if isinstance(token_ids, int):
                    token_ids = [token_ids]

                for window_ids, weight in self._split_token_ids(token_ids):
                    input_ids = self._add_special_tokens(list(window_ids))
                    if len(input_ids) > self.max_seq_length:
                        raise RuntimeError(
                            "Tokenizer produced a window longer than "
                            f"max_seq_length={self.max_seq_length}."
                        )
                    prepared_windows.append({
                        "input_ids": input_ids,
                        "attention_mask": [1] * len(input_ids),
                    })
                    window_owners.append(owner)
                    window_weights.append(float(weight))

            vectors_by_owner: list[list[tuple[torch.Tensor, float]]] = [
                [] for _ in input_batch
            ]

            # Batch token windows: one long code chunk may create many windows.
            for window_start in range(0, len(prepared_windows), batch_size):
                window_end = min(window_start + batch_size, len(prepared_windows))
                encoded = self.tokenizer.pad(
                    prepared_windows[window_start:window_end],
                    padding=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}

                outputs = self.transformer(**encoded)
                segment_embeddings = self._mean_pool(
                    outputs, encoded["attention_mask"]
                )
                if normalize_embeddings:
                    segment_embeddings = torch.nn.functional.normalize(
                        segment_embeddings.float(), p=2, dim=1
                    )

                for local_index, vector in enumerate(segment_embeddings):
                    global_index = window_start + local_index
                    owner = window_owners[global_index]
                    weight = window_weights[global_index]
                    vectors_by_owner[owner].append((vector.detach(), weight))

            for owner_vectors in vectors_by_owner:
                if not owner_vectors:
                    combined = torch.zeros(self.dimension, dtype=torch.float32)
                else:
                    weighted_sum = torch.zeros(self.dimension, dtype=torch.float32)
                    total_weight = 0.0
                    for vector, weight in owner_vectors:
                        weighted_sum += vector.float().cpu() * weight
                        total_weight += weight
                    combined = weighted_sum / max(total_weight, 1.0)

                if normalize_embeddings:
                    combined = torch.nn.functional.normalize(combined, p=2, dim=0)
                all_embeddings.append(combined.float().cpu())

        result = torch.stack(all_embeddings, dim=0)
        if convert_to_numpy:
            return result.numpy()
        return result


class CodeEmbedder:
    """Create semantic embeddings for RepoMIND code chunks."""

    def __init__(self, model_name: str | None = None):
        resolved_model = (
            model_name
            or os.getenv("EMBEDDING_MODEL")
            or MODEL_NAME
        ).strip()
        self.model_name = resolved_model
        self.model = TransformerSentenceEncoder(resolved_model)

    @staticmethod
    def prepare_text(chunk: dict) -> str:
        """Prepare structured code for embedding."""
        language = chunk.get("language", "")
        chunk_type = chunk.get("type", "")
        name = chunk.get("name", "")
        class_name = chunk.get("class_name")
        file_path = chunk.get("relative_file", chunk.get("file", ""))
        code = chunk.get("code", "")
        location = f"{class_name}.{name}" if class_name else name

        return (
            f"Language: {language}\n"
            f"Type: {chunk_type}\n"
            f"Name: {location}\n"
            f"File: {file_path}\n\n"
            f"Code:\n{code}"
        )

    def embed_chunks(self, chunks: list[dict], batch_size: int = 32) -> np.ndarray:
        """Create one embedding vector per code chunk, covering all its tokens."""
        if not chunks:
            raise ValueError("No code chunks were provided.")

        texts = [self.prepare_text(chunk) for chunk in chunks]
        print(f"[INFO] Creating embeddings for {len(texts)} chunks...")
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )


if __name__ == "__main__":
    from chunking.ast_chunker import chunk_repository

    print("RepoMIND Embedding Engine")
    print("=" * 40)
    repo_path = input("Enter repository path: ").strip()

    try:
        chunks = chunk_repository(repo_path)
        print(f"[SUCCESS] Loaded {len(chunks)} chunks.")
        embedder = CodeEmbedder()
        embeddings = embedder.embed_chunks(chunks[:5])
        print(f"[SUCCESS] Embeddings shape: {embeddings.shape}")
        print(f"[INFO] Device: {embedder.model.device}")
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}")


import os
import torch
from dotenv import load_dotenv

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

load_dotenv()

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CodeReranker:
    """Rerank retrieved code chunks using a cross-encoder."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 4,
        max_length: int = 512,
    ):
        resolved_model = (
            model_name
            or os.getenv("RERANKER_MODEL")
            or MODEL_NAME
        ).strip()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if max_length < 8:
            raise ValueError("max_length must be at least 8.")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.batch_size = batch_size

        print("[INFO] Initializing RepoMIND Reranker...")
        print(f"[INFO] Reranker model: {resolved_model}")
        print(f"[INFO] Reranker device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved_model
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            resolved_model
        ).to(self.device)

        self.model.eval()

        model_limit = getattr(
            self.model.config,
            "max_position_embeddings",
            max_length,
        )

        self.max_length = min(
            max_length,
            model_limit,
        )

        print("[SUCCESS] Reranker loaded.")

    @torch.inference_mode()
    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int | None = None,
    ) -> list[dict]:
        """Score query-code pairs and return the best-ranked chunks."""

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        if not candidates:
            return []

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive.")

        scored_results = []

        # Process candidates in small batches.
        for start in range(
            0,
            len(candidates),
            self.batch_size,
        ):
            batch = candidates[
                start:start + self.batch_size
            ]

            code_chunks = [
                str(item.get("code") or "")
                for item in batch
            ]

            # Cross-encoder evaluates the question
            # and code together.
            encoded = self.tokenizer(
                [query] * len(batch),
                code_chunks,
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            outputs = self.model(**encoded)

            scores = (
                outputs.logits
                .reshape(-1)
                .detach()
                .float()
                .cpu()
                .tolist()
            )

            for candidate, score in zip(batch, scores):
                result = dict(candidate)

                result["rerank_score"] = float(score)

                scored_results.append(result)

        # Highest relevance score first.
        scored_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        if top_k is not None:
            scored_results = scored_results[:top_k]

        return scored_results

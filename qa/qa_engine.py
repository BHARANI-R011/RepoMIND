import re
import time
from pathlib import Path

import torch
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
    BitsAndBytesConfig,
)

from retrieval.retriever import CodeRetriever


# ============================================================
# CodeRAG configuration
# ============================================================
MODEL_ID = "google/gemma-4-E2B-it"
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "code_chunks"

MAX_RESULTS = 8
MAX_CODE_CHARS = 1200
# Keep exact symbol matches much longer so method bodies are not cut off.
MAX_EXACT_SYMBOL_CODE_CHARS = 8000
MAX_NEW_TOKENS = 512


class CodeRAG:
    """Code question-answering using ChromaDB and GPU-quantized Gemma 4."""

    def __init__(self):
        print("=" * 64)
        print("CodeRAG — Gemma 4 4-bit GPU mode")
        print("=" * 64)

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. This configuration intentionally requires "
                "the NVIDIA GPU and will not silently fall back to CPU."
            )

        print(f"[INFO] PyTorch: {torch.__version__}")
        print(f"[INFO] PyTorch CUDA build: {torch.version.cuda}")
        print(f"[INFO] NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[INFO] Total GPU memory: {total_vram:.2f} GiB")

        # Connect to existing ChromaDB index.
        print("\n[1/3] Connecting to ChromaDB...")
        self.retriever = CodeRetriever(
            chroma_path=CHROMA_PATH,
            collection_name=COLLECTION_NAME,
        )
        try:
            print(f"[SUCCESS] Indexed chunks: {self.retriever.store.count()}")
        except Exception:
            print("[INFO] Connected to the existing collection.")

        # Load processor from the already-cached Hugging Face model files.
        print("\n[2/3] Loading Gemma 4 processor...")
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        print("[SUCCESS] Processor loaded.")

        # Quantize the model to 4-bit NF4 to reduce weight memory use.
        # Assign the root module to cuda:0: if it cannot fit, loading should
        # fail instead of automatically moving the model to CPU/disk.
        print("\n[3/3] Loading Gemma 4 in 4-bit on the NVIDIA GPU...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_storage=torch.float16,
        )

        self.model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
            quantization_config=quantization_config,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        self.model.eval()

        # Verify placement; do not continue silently if the expected placement
        # has not happened.
        device_map = getattr(self.model, "hf_device_map", {})
        print("\n[DEBUG] Actual model device map:")
        if device_map:
            for module_name, device in device_map.items():
                print(f"  {module_name or '<root>'}: {device}")
        else:
            print("  hf_device_map is unavailable")

        non_gpu_devices = {
            str(device) for device in device_map.values()
            if str(device) not in {"0", "cuda:0"}
        }
        if non_gpu_devices:
            raise RuntimeError(
                "The model was not placed entirely on the NVIDIA GPU. "
                f"Found non-GPU device(s): {sorted(non_gpu_devices)}. "
                "No CPU inference will be attempted by this script."
            )

        try:
            embedding_device = self.model.get_input_embeddings().weight.device
            print(f"[DEBUG] Input embedding device: {embedding_device}")
            if embedding_device.type != "cuda":
                raise RuntimeError(
                    f"Input embeddings are on {embedding_device}, not CUDA. "
                    "Refusing to continue with CPU-heavy inference."
                )
        except AttributeError:
            print("[WARNING] Could not inspect input embedding device directly.")

        self.print_gpu_memory("After model loading", include_peak=False)
        print("\n[SUCCESS] Gemma 4 loaded in 4-bit GPU mode.")
        print("[INFO] CodeRAG is ready.")
        print("=" * 64)

    @staticmethod
    def print_gpu_memory(stage: str, include_peak: bool = False):
        print(f"\n[GPU] {stage}")
        if not torch.cuda.is_available():
            print("[GPU] CUDA unavailable.")
            return
        try:
            torch.cuda.synchronize(0)
            allocated = torch.cuda.memory_allocated(0) / (1024**3)
            reserved = torch.cuda.memory_reserved(0) / (1024**3)
            print(f"[GPU] Allocated: {allocated:.3f} GiB")
            print(f"[GPU] Reserved:  {reserved:.3f} GiB")
            if include_peak:
                peak = torch.cuda.max_memory_allocated(0) / (1024**3)
                print(f"[GPU] Peak allocated: {peak:.3f} GiB")
        except Exception as exc:
            print(f"[GPU] Could not retrieve memory statistics: {exc}")

    @staticmethod
    def extract_code(result: dict) -> str:
        """Get source text from common retrieval result shapes."""
        for key in ("content", "document", "text", "code", "chunk", "chunk_text"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return "[Code content was not included in the retrieved result.]"

    @staticmethod
    def build_context(results: list[dict]) -> str:
        """Build numbered source context from retrieval metadata and code."""
        sections = []
        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata") or {}
            file_name = (
                metadata.get("file")
                or metadata.get("path")
                or metadata.get("source")
                or metadata.get("file_path")
                or "unknown file"
            )
            start_line = metadata.get(
                "start_line", metadata.get("line_start", metadata.get("start", "?"))
            )
            end_line = metadata.get(
                "end_line", metadata.get("line_end", metadata.get("end", "?"))
            )
            language = metadata.get("language", "unknown")
            symbol = metadata.get("name") or metadata.get("symbol") or "unknown symbol"
            chunk_type = metadata.get("type", "code")
            class_name = metadata.get("class_name") or ""
            raw_code = CodeRAG.extract_code(result)

            # Exact symbol matches are the strongest evidence for targeted
            # questions. Preserve a much larger excerpt for them; keep other
            # semantic results short to control prompt size and GPU memory.
            match_type = str(result.get("match_type", "semantic"))
            code_limit = (
                MAX_EXACT_SYMBOL_CODE_CHARS
                if match_type == "exact_symbol"
                else MAX_CODE_CHARS
            )
            code = raw_code[:code_limit]
            if len(raw_code) > code_limit:
                code += "\n...[source excerpt truncated]..."

            section = (
                f"[SOURCE {index}]\n"
                f"Symbol: {symbol}\n"
                f"Type: {chunk_type}\n"
                f"Parent class: {class_name or 'none'}\n"
                f"File: {file_name}:{start_line}-{end_line}\n"
                f"Language: {language}\n"
                f"Code excerpt:\n{code}\n"
            )
            sections.append(section)

        return "\n\n".join(sections) if sections else "No relevant code chunks were retrieved."

    @staticmethod
    def _source_roots() -> list:
        """Return likely local repository roots used by the Phase 1 indexer."""
        data_dir = Path("data")
        roots = []
        repositories_dir = data_dir / "repositories"
        if repositories_dir.is_dir():
            for owner_dir in repositories_dir.iterdir():
                if owner_dir.is_dir():
                    for repo_dir in owner_dir.iterdir():
                        if repo_dir.is_dir():
                            roots.append(repo_dir)

        # Support the original Phase 1 layout (for example, data/requests).
        if data_dir.is_dir():
            for child in data_dir.iterdir():
                if child.is_dir() and child.name not in {"repositories", "chroma_db"}:
                    roots.append(child)

        # Deduplicate while preserving order.
        unique_roots = []
        seen = set()
        for root in roots:
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            if resolved not in seen:
                seen.add(resolved)
                unique_roots.append(root)
        return unique_roots

    @staticmethod
    def _check_source_location(metadata: dict) -> str:
        """Cross-check the indexed start line against a local source file."""
        file_name = str(metadata.get("file") or metadata.get("path") or "").replace("\\", "/")
        symbol = str(metadata.get("name") or "")
        chunk_type = str(metadata.get("type") or "").lower()

        try:
            start_line = int(metadata.get("start_line"))
            end_line = int(metadata.get("end_line"))
        except (TypeError, ValueError):
            return "indexed line metadata unavailable"

        if not file_name or start_line < 1 or end_line < start_line:
            return "indexed line metadata unavailable"

        candidates = []
        supplied_path = Path(file_name)
        if supplied_path.is_absolute() and supplied_path.is_file():
            candidates.append(supplied_path)
        else:
            for root in CodeRAG._source_roots():
                candidate = root / Path(file_name)
                if candidate.is_file():
                    candidates.append(candidate)

        if not candidates:
            return "local source file unavailable; using indexed metadata"

        for candidate in candidates:
            try:
                lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            if end_line > len(lines) or start_line > len(lines):
                continue

            # AST chunks should begin on the declaration line. For Python, this
            # checks the exact class/function name; for Java, it checks the
            # declaration text using the symbol name and opening parenthesis.
            declaration = lines[start_line - 1]
            if chunk_type in {"class", "interface", "enum"}:
                matches = re.search(
                    rf"\b(?:class|interface|enum)\s+{re.escape(symbol)}\b",
                    declaration,
                ) is not None
            elif str(metadata.get("language", "")).lower() == "python":
                matches = re.search(
                    rf"\b(?:async\s+)?def\s+{re.escape(symbol)}\s*\(",
                    declaration,
                ) is not None
            else:
                matches = re.search(rf"\b{re.escape(symbol)}\s*\(", declaration) is not None

            if matches:
                return "source declaration matches indexed start line"

        return "local file found, but declaration did not match indexed start line"

    @staticmethod
    def build_verified_sources(results: list[dict]) -> str:
        """Generate citations directly from index metadata, not model output."""
        if not results:
            return "\n\nVerified source locations: no source chunks were retrieved."

        lines = ["\n\nSource locations (indexed metadata; local declaration check shown):"]
        seen = set()
        for result in results:
            metadata = result.get("metadata") or {}
            file_name = (
                metadata.get("file")
                or metadata.get("path")
                or metadata.get("source")
                or metadata.get("file_path")
                or "unknown file"
            )
            symbol = metadata.get("name") or metadata.get("symbol") or "unknown symbol"
            chunk_type = metadata.get("type") or "code"
            class_name = metadata.get("class_name") or ""
            start_line = metadata.get("start_line", "?")
            end_line = metadata.get("end_line", "?")
            key = (str(file_name), str(symbol), str(chunk_type), str(start_line), str(end_line))
            if key in seen:
                continue
            seen.add(key)

            parent = f", member of `{class_name}`" if class_name and class_name != symbol else ""
            validation = CodeRAG._check_source_location(metadata)
            lines.append(
                f"- `{symbol}` ({chunk_type}{parent}) — "
                f"`{file_name}:{start_line}-{end_line}`; source check: {validation}."
            )

        return "\n".join(lines)

    @staticmethod
    def remove_unverified_citations(text: str) -> str:
        """Strip model-generated paths/line claims; append deterministic references instead."""
        # Remove model-invented numbered source labels; the application creates
        # its own final source list from Chroma metadata.
        text = re.sub(r"\[\s*SOURCE\s*\d+\s*\]", "", text, flags=re.IGNORECASE)

        # Replace source file citations (with or without line spans) so incorrect
        # numeric ranges from generation are not presented as authoritative.
        file_ref = re.compile(
            r"`?(?:[A-Za-z0-9_.-]+[\\/])*[A-Za-z0-9_.-]+\.(?:py|java)`?"
            r"(?:\s*:\s*\d+(?:\s*[-–]\s*\d+)?)?",
            flags=re.IGNORECASE,
        )
        text = file_ref.sub("the indexed source file", text)
        text = re.sub(r"`+\s*the indexed source file\s*`+", "the indexed source file", text, flags=re.IGNORECASE)
        text = re.sub(r"the indexed source file`+", "the indexed source file", text, flags=re.IGNORECASE)
        text = re.sub(
            r"\(?\s*(?:(?:at|on|in)\s+)?(?:source\s*:\s*)?(?:lines?\s*)\d+\s*(?:[-–]\s*\d+)?\s*\)?",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\(\s*\)", "", text)
        text = re.sub(r"[ \t]+([,.;:])", r"\1", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def answer(self, question: str) -> str:
        question = question.strip()
        if not question:
            return "Please enter a question."

        print("\n[INFO] Retrieving relevant code...")
        print(f"\n[INFO] Searching: {question}")
        retrieval_start = time.perf_counter()
        results = self.retriever.retrieve(question, n_results=MAX_RESULTS)
        retrieval_time = time.perf_counter() - retrieval_start
        print(f"[INFO] Retrieved {len(results)} result(s).")
        print(f"[INFO] Retrieval time: {retrieval_time:.2f} seconds")
        context = self.build_context(results)

        prompt = f"""
You are CodeRAG, a programming assistant that answers questions using retrieved
source code and general programming knowledge.

INSTRUCTIONS:
1. Answer the user's question directly and accurately. Respect any requested word limit.
2. Use the retrieved repository code when it is relevant.
3. Refer to class and method names in your prose, but DO NOT write file paths, line
   numbers, or inline citations. The application will append source locations directly
   from indexed metadata and check them against local source files when available.
4. Never guess a class, method, file, line number, or code behavior.
5. If the retrieved context is insufficient to answer, say what is missing.
6. For unrelated questions, answer from general knowledge without claiming it is
   repository-based.
7. Be concise and distinguish facts shown by code from reasonable inference.

RETRIEVED REPOSITORY CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER (do not include file paths, line numbers, or citations):
""".strip()

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        print("\n[INFO] Preparing model inputs...")
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Model is intentionally loaded fully onto cuda:0.
        inputs = inputs.to("cuda:0")
        prompt_length = inputs["input_ids"].shape[-1]
        print(f"[INFO] Prompt tokens: {prompt_length}")
        print("[INFO] Input device: cuda:0")
        print(f"[INFO] Maximum new tokens: {MAX_NEW_TOKENS}")
        print("[INFO] Generating answer with Gemma 4 on the NVIDIA GPU...")

        torch.cuda.reset_peak_memory_stats(0)
        generation_start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
            )
        torch.cuda.synchronize(0)
        generation_time = time.perf_counter() - generation_start

        answer_ids = output_ids[0][prompt_length:]
        generated_tokens = len(answer_ids)
        speed = generated_tokens / generation_time if generation_time > 0 else 0.0
        answer = self.processor.decode(answer_ids, skip_special_tokens=True).strip()
        answer = self.remove_unverified_citations(answer)
        verified_sources = self.build_verified_sources(results)
        if verified_sources:
            answer = (answer + verified_sources).strip()

        print("\n" + "-" * 64)
        print("[PERFORMANCE] GENERATION STATISTICS")
        print(f"[PERFORMANCE] Generated tokens: {generated_tokens}")
        print(f"[PERFORMANCE] Generation time: {generation_time:.2f} seconds")
        print(f"[PERFORMANCE] Speed: {speed:.2f} tokens/second")
        self.print_gpu_memory("After answer generation", include_peak=True)
        print("-" * 64)

        if generated_tokens >= MAX_NEW_TOKENS:
            answer += "\n\n[Note: The answer reached the configured token limit. Ask a follow-up for more detail.]"
        return answer or "Gemma did not return a readable answer. Check the generation logs."

    def run(self):
        print("\nCodeRAG interactive mode")
        print("Type 'exit' or 'quit' to stop.")
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\n[INFO] CodeRAG stopped.")
                break
            if question.lower() in {"exit", "quit"}:
                print("[INFO] CodeRAG stopped.")
                break
            if not question:
                continue
            # Start the end-to-end timer after the user submits the question.
            # This includes retrieval, prompt preparation, generation, decoding,
            # and printing the finished answer. It excludes model startup and typing.
            response_start = time.perf_counter()

            try:
                answer = self.answer(question)
                print("\n" + "=" * 64)
                print("ANSWER")
                print("=" * 64)
                print(answer)
                print("=" * 64)

                total_response_time = time.perf_counter() - response_start
                print(
                    "[PERFORMANCE] Total question-to-answer time: "
                    f"{total_response_time:.2f} seconds"
                )
            except Exception as exc:
                total_response_time = time.perf_counter() - response_start
                print(f"\n[ERROR] Could not answer the question: {exc}")
                print(
                    "[PERFORMANCE] Time until error: "
                    f"{total_response_time:.2f} seconds"
                )
                print("[INFO] See the traceback above if one was displayed.")


if __name__ == "__main__":
    app = CodeRAG()
    app.run()

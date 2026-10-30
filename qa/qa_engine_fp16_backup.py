
import os
import time

import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

from retrieval.retriever import CodeRetriever


# ============================================================
# CodeRAG configuration
# ============================================================

MODEL_ID = "google/gemma-4-E2B-it"

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "code_chunks"

OFFLOAD_DIR = "offload"

MAX_RESULTS = 4
MAX_CODE_CHARS = 1400
MAX_NEW_TOKENS = 512


class CodeRAG:
    """Code question-answering system using retrieval and Gemma 4."""

    def __init__(self):
        print("=" * 60)
        print("                 CodeRAG")
        print("=" * 60)

        # ----------------------------------------------------
        # 1. Connect to the existing ChromaDB collection
        # ----------------------------------------------------
        print("\n[1/3] Connecting to ChromaDB...")

        self.retriever = CodeRetriever(
            chroma_path=CHROMA_PATH,
            collection_name=COLLECTION_NAME,
        )

        try:
            chunk_count = self.retriever.store.count()
        except Exception:
            chunk_count = "unknown"

        print(f"[SUCCESS] Indexed chunks: {chunk_count}")

        # ----------------------------------------------------
        # 2. Load Gemma processor
        # ----------------------------------------------------
        print("\n[2/3] Loading Gemma 4 processor...")

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)

        print("[SUCCESS] Processor loaded.")

        # ----------------------------------------------------
        # 3. Load Gemma model
        # ----------------------------------------------------
        print("\n[3/3] Loading Gemma 4...")

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check your PyTorch installation "
                "and NVIDIA GPU configuration."
            )

        print(f"[INFO] PyTorch version: {torch.__version__}")
        print(f"[INFO] CUDA version: {torch.version.cuda}")
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"[INFO] Total GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GiB"
        )

        os.makedirs(OFFLOAD_DIR, exist_ok=True)

        self.model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.float16,
            device_map="auto",
            max_memory={
                0: "3GiB",
                "cpu": "9GiB",
            },
            offload_folder=OFFLOAD_DIR,
            low_cpu_mem_usage=True,
        )

        self.model.eval()

        # ----------------------------------------------------
        # Device-placement diagnostics
        # ----------------------------------------------------
        print("\n" + "=" * 60)
        print("[DEBUG] GEMMA DEVICE PLACEMENT")
        print("=" * 60)

        device_map = getattr(self.model, "hf_device_map", {})

        if device_map:
            device_counts = {}
            device_examples = {}

            for module_name, device in device_map.items():
                device_name = str(device)

                device_counts[device_name] = (
                    device_counts.get(device_name, 0) + 1
                )

                device_examples.setdefault(device_name, [])

                if len(device_examples[device_name]) < 3:
                    device_examples[device_name].append(module_name)

            for device_name, count in device_counts.items():
                if device_name == "0":
                    explanation = "GPU (cuda:0)"
                elif device_name == "cpu":
                    explanation = "System RAM / CPU"
                elif device_name == "disk":
                    explanation = "Disk offloading"
                else:
                    explanation = device_name

                print(
                    f"\n  Device: {device_name} ({explanation})"
                )
                print(f"  Module entries: {count}")

                for module_name in device_examples[device_name]:
                    print(f"    - {module_name}")

        else:
            print("[WARNING] hf_device_map is unavailable.")

        try:
            embedding_device = self.model.get_input_embeddings().weight.device
            print(f"\n[DEBUG] Input embedding device: {embedding_device}")
        except Exception as exc:
            print(f"\n[DEBUG] Could not inspect input embedding device: {exc}")

        self.print_gpu_memory("After model loading")

        print("\n[SUCCESS] Gemma 4 loaded.")
        print("[INFO] CodeRAG is ready.")
        print("=" * 60)

    # --------------------------------------------------------
    # GPU memory diagnostics
    # --------------------------------------------------------
    @staticmethod
    def print_gpu_memory(stage: str, include_peak: bool = False):
        """Print CUDA memory statistics for the current process."""

        print(f"\n[GPU] {stage}")

        if not torch.cuda.is_available():
            print("[GPU] CUDA is unavailable.")
            return

        try:
            torch.cuda.synchronize(0)

            allocated = torch.cuda.memory_allocated(0) / 1024**3
            reserved = torch.cuda.memory_reserved(0) / 1024**3

            print(f"[GPU] Allocated memory: {allocated:.3f} GiB")
            print(f"[GPU] Reserved memory:  {reserved:.3f} GiB")

            if include_peak:
                peak = torch.cuda.max_memory_allocated(0) / 1024**3
                print(f"[GPU] Peak allocated memory: {peak:.3f} GiB")

        except Exception as exc:
            print(f"[GPU] Could not retrieve memory statistics: {exc}")

    # --------------------------------------------------------
    # Extract code from retrieved results
    # --------------------------------------------------------
    @staticmethod
    def extract_code(result: dict) -> str:
        """Support common field names used for retrieved code chunks."""

        for key in (
            "content",
            "document",
            "text",
            "code",
            "chunk",
            "chunk_text",
        ):
            value = result.get(key)

            if isinstance(value, str) and value.strip():
                return value

        return "[Code content was not included in the retrieved result.]"

    # --------------------------------------------------------
    # Format retrieved code and source citations
    # --------------------------------------------------------
    @staticmethod
    def build_context(results: list[dict]) -> str:
        """Format retrieved chunks with their source locations."""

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
                "start_line",
                metadata.get("line_start", metadata.get("start", "?")),
            )

            end_line = metadata.get(
                "end_line",
                metadata.get("line_end", metadata.get("end", "?")),
            )

            language = metadata.get("language", "unknown")
            symbol = (
                metadata.get("name")
                or metadata.get("symbol")
                or metadata.get("function_name")
                or metadata.get("class_name")
                or ""
            )

            code = CodeRAG.extract_code(result)
            code = code[:MAX_CODE_CHARS]

            source = f"{file_name}:{start_line}-{end_line}"

            section = (
                f"[SOURCE {index}]\n"
                f"File: {source}\n"
                f"Language: {language}\n"
            )

            if symbol:
                section += f"Symbol: {symbol}\n"

            section += f"Code:\n{code}\n"
            sections.append(section)

        if not sections:
            return "No relevant code chunks were retrieved."

        return "\n\n".join(sections)

    # --------------------------------------------------------
    # Generate an answer
    # --------------------------------------------------------
    def answer(self, question: str) -> str:
        question = question.strip()

        if not question:
            return "Please enter a question."

        # Retrieve relevant code
        print("\n[INFO] Retrieving relevant code...")
        print(f"\n[INFO] Searching: {question}")

        retrieval_start = time.perf_counter()

        results = self.retriever.retrieve(
            question,
            n_results=MAX_RESULTS,
        )

        retrieval_time = time.perf_counter() - retrieval_start

        print(f"[INFO] Retrieved {len(results)} result(s).")
        print(f"[INFO] Retrieval time: {retrieval_time:.2f} seconds")

        context = self.build_context(results)

        # Construct the prompt
        prompt = f"""
You are CodeRAG, a programming assistant that answers questions
using retrieved source code and general programming knowledge.

INSTRUCTIONS:
1. Answer the user's question directly and accurately.
2. Use the repository context when it is relevant to the question.
3. Cite repository evidence using the exact file and line range shown
   in the context, for example: src/example.py:10-25.
4. Do not invent filenames, line numbers, functions, or code behavior.
5. If the repository context does not contain enough evidence, state
   that limitation clearly.
6. For questions unrelated to the repository, answer using general
   knowledge and make it clear that the answer is not repository-based.
7. Explain important code paths step by step when the user asks for detail.
8. Keep the answer clear, useful, and reasonably concise.

RETRIEVED REPOSITORY CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
""".strip()

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt,
                    }
                ],
            }
        ]

        print("\n[INFO] Preparing model inputs...")

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Preserve the existing input-placement approach.
        # Accelerate dispatch hooks handle other device-mapped layers.
        input_device = self.model.get_input_embeddings().weight.device
        inputs = inputs.to(input_device)

        prompt_length = inputs["input_ids"].shape[-1]

        print(f"[INFO] Prompt tokens: {prompt_length}")
        print(f"[INFO] Input device: {input_device}")
        print(f"[INFO] Maximum new tokens: {MAX_NEW_TOKENS}")
        print("[INFO] Generating answer with Gemma 4...")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

        generation_start = time.perf_counter()

        try:
            with torch.inference_mode():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    use_cache=True,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize(0)

        except Exception as exc:
            print(f"\n[ERROR] Gemma generation failed: {exc}")
            raise

        generation_time = time.perf_counter() - generation_start

        answer_ids = output_ids[0][prompt_length:]
        generated_tokens = len(answer_ids)

        if generated_tokens > 0 and generation_time > 0:
            tokens_per_second = generated_tokens / generation_time
        else:
            tokens_per_second = 0.0

        answer = self.processor.decode(
            answer_ids,
            skip_special_tokens=True,
        ).strip()

        # Show actual generation measurements
        print("\n" + "-" * 60)
        print("[PERFORMANCE] GENERATION STATISTICS")
        print("-" * 60)
        print(f"[PERFORMANCE] Generated tokens: {generated_tokens}")
        print(f"[PERFORMANCE] Generation time: {generation_time:.2f} seconds")
        print(f"[PERFORMANCE] Speed: {tokens_per_second:.2f} tokens/second")

        self.print_gpu_memory(
            "After answer generation",
            include_peak=True,
        )

        print("-" * 60)

        if generated_tokens >= MAX_NEW_TOKENS:
            answer += (
                "\n\n[Note: The answer reached the configured token limit. "
                "Ask a follow-up question for more detail.]"
            )

        if not answer:
            answer = (
                "Gemma did not return a readable answer. "
                "Check the generation logs above."
            )

        return answer

    # --------------------------------------------------------
    # Interactive terminal interface
    # --------------------------------------------------------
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

            try:
                answer = self.answer(question)

                print("\n" + "=" * 60)
                print("ANSWER")
                print("=" * 60)
                print(answer)
                print("=" * 60)

            except Exception as exc:
                print(f"\n[ERROR] Could not answer the question: {exc}")


if __name__ == "__main__":
    app = CodeRAG()
    app.run()

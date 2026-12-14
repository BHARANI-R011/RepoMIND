"""Local Transformers inference provider supporting CPU and CUDA (with 4-bit NF4)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from llm.llm_provider import build_bug_prompts, build_qa_prompts
from llm.model_downloader import verify_local_model


class LocalTransformersProvider:
    """Runs local Hugging Face models via transformers (+ bitsandbytes on CUDA)."""

    def __init__(
        self,
        *,
        model_name: str,
        model_path: str | Path,
        device_preference: str = "auto",
        quantization: str = "FP16/FP32",
        context_length: int = 4096,
        max_new_tokens: int = 512,
    ):
        self.model_name = model_name
        self.model_path = Path(model_path)
        self.device_preference = device_preference
        self.quantization = quantization
        self.context_length = context_length
        self.max_new_tokens = max_new_tokens

        self._tokenizer: Any = None
        self._processor: Any = None
        self._model: Any = None
        self._is_gemma4 = "gemma-4" in model_name.lower()

    def is_available(self) -> tuple[bool, str]:
        """Verify local model files exist and appear valid without loading weights."""
        if not self.model_path.exists():
            return False, (
                f"Local model directory is missing: {self.model_path}. "
                "Re-run setup or download the model again."
            )
        valid, msg = verify_local_model(self.model_path)
        if not valid:
            return False, msg
        return True, f"Local model '{self.model_name}' ready at '{self.model_path}' ({self.quantization})"

    def _resolve_device(self, torch_module: Any) -> str:
        if self.device_preference == "cpu":
            return "cpu"
        if self.device_preference in {"cuda", "auto"} and torch_module.cuda.is_available():
            try:
                _ = torch_module.zeros((2, 2), device="cuda:0")
                return "cuda"
            except Exception as exc:
                if self.device_preference == "cuda":
                    raise RuntimeError(
                        f"CUDA initialization failed: {exc}. "
                        "Switch device preference to CPU in Settings."
                    ) from exc
        return "cpu"

    def load(self) -> None:
        """Lazily load tokenizer/processor and model weights."""
        if self._model is not None:
            return

        available, msg = self.is_available()
        if not available:
            raise RuntimeError(msg)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._resolve_device(torch)
        use_4bit = (
            device == "cuda"
            and "4-bit" in self.quantization.lower()
        )

        load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                load_kwargs["device_map"] = {"": 0}
                load_kwargs["dtype"] = torch.float16
            except Exception as exc:
                raise RuntimeError(
                    f"4-bit quantization requested but failed to initialize: {exc}"
                ) from exc
        elif device == "cuda":
            load_kwargs["dtype"] = torch.float16
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["dtype"] = torch.float32

        if self._is_gemma4:
            from transformers import AutoModelForMultimodalLM, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(str(self.model_path))
            self._model = AutoModelForMultimodalLM.from_pretrained(
                str(self.model_path), **load_kwargs
            )
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            if (
                getattr(self._tokenizer, "pad_token_id", None) is None
                and getattr(self._tokenizer, "eos_token_id", None) is not None
            ):
                self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
            self._model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path), **load_kwargs
            )
            if device == "cpu":
                self._model = self._model.to("cpu")

        self._model.eval()

    def _run_generation(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            import torch

            self.load()
            max_tokens = max_new_tokens or self.max_new_tokens

            if self._is_gemma4 and self._processor is not None:
                messages: list[dict[str, Any]] = []
                if history:
                    for turn in history:
                        role = turn.get("role", "user")
                        content = str(turn.get("content", ""))
                        if content:
                            messages.append({"role": role, "content": [{"type": "text", "text": content}]})
                messages.append(
                    {"role": "user", "content": [{"type": "text", "text": f"{system_prompt}\n\n{user_prompt}"}]}
                )
                inputs = self._processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.context_length,
                )
                target_device = self._model.get_input_embeddings().weight.device
                inputs = inputs.to(target_device)
                prompt_len = inputs["input_ids"].shape[-1]
                with torch.inference_mode():
                    output_ids = self._model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=temperature > 0.0,
                        temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                    )
                answer_ids = output_ids[0][prompt_len:]
                text = self._processor.decode(answer_ids, skip_special_tokens=True).strip()
            else:
                messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
                if history:
                    messages.extend(history)
                messages.append({"role": "user", "content": user_prompt})

                if hasattr(self._tokenizer, "apply_chat_template"):
                    prompt_text = self._tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    prompt_text = f"{system_prompt}\n\n{user_prompt}\n"

                inputs = self._tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.context_length,
                )
                target_device = next(self._model.parameters()).device
                inputs = {k: v.to(target_device) for k, v in inputs.items()}
                prompt_len = inputs["input_ids"].shape[-1]

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0.0,
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature

                with torch.inference_mode():
                    output_ids = self._model.generate(**inputs, **gen_kwargs)
                answer_ids = output_ids[0][prompt_len:]
                text = self._tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

            elapsed_ms = (time.perf_counter() - started) * 1000
            return {
                "success": True,
                "answer": text,
                "model": self.model_name,
                "latency_ms": elapsed_ms,
                "prompt_tokens": int(prompt_len),
                "completion_tokens": int(len(answer_ids)),
                "error": None,
            }
        except Exception as exc:
            return {
                "success": False,
                "error": f"Local inference failed for '{self.model_name}': {exc}",
                "answer": "",
                "latency_ms": (time.perf_counter() - started) * 1000,
                "model": self.model_name,
            }

    def test_generation(self) -> tuple[bool, str]:
        """Load the local model and generate a tiny sample response."""
        res = self._run_generation(
            system_prompt="You are a concise assistant.",
            user_prompt="Reply with the word READY.",
            temperature=0.0,
            max_new_tokens=16,
        )
        if res.get("success"):
            return True, f"Model loaded and generated sample output: {res.get('answer', '')[:80]}"
        return False, str(res.get("error") or "Unknown generation failure.")

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        sys_p, usr_p = build_qa_prompts(
            question,
            retrieved_chunks,
            max_context_chars=min(12000, self.context_length * 3),
        )
        return self._run_generation(sys_p, usr_p, temperature=temperature, history=history)

    def investigate_bug(
        self,
        error_report: str,
        retrieved_chunks: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        sys_p, usr_p = build_bug_prompts(
            error_report,
            retrieved_chunks,
            max_context_chars=min(12000, self.context_length * 3),
        )
        return self._run_generation(sys_p, usr_p, temperature=temperature)


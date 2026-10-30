import torch
from transformers import (
    AutoProcessor,
    AutoModelForMultimodalLM,
)

MODEL_ID = "google/gemma-4-E2B-it"
OFFLOAD_DIR = "offload"


def main():
    print("=" * 60)
    print("CodeRAG - Gemma 4 Test")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check PyTorch."
        )

    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] PyTorch: {torch.__version__}")
    print("[INFO] Loading in FP16 with CPU/disk offloading.")
    print("[INFO] This may be slower than 4-bit GPU inference.")

    # Load the multimodal processor.
    print("\n[1/3] Loading processor...")

    processor = AutoProcessor.from_pretrained(
        MODEL_ID
    )

    print("[SUCCESS] Processor loaded.")

    # Load in FP16 without BitsAndBytes quantization.
    # Leave some GPU and system memory available for runtime.
    print("\n[2/3] Loading Gemma 4...")

    model = AutoModelForMultimodalLM.from_pretrained(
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

    model.eval()

    print("[SUCCESS] Model loaded.")
    print("[INFO] Device map:")

    for module, device in list(
        model.hf_device_map.items()
    )[:20]:
        print(f"  {module}: {device}")

    if len(model.hf_device_map) > 20:
        print("  ... additional modules omitted")

    # Generate a short text-only response.
    print("\n[3/3] Testing text generation...")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Explain in two short sentences "
                        "what an HTTP adapter does in "
                        "a Python HTTP client."
                    ),
                }
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    # Inputs must start on the model's input device.
    input_device = model.get_input_embeddings().weight.device
    inputs = inputs.to(input_device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )

    prompt_length = inputs["input_ids"].shape[-1]

    answer = processor.decode(
        output_ids[0][prompt_length:],
        skip_special_tokens=True,
    ).strip()

    print("\n" + "=" * 60)
    print("GEMMA 4 RESPONSE")
    print("=" * 60)
    print(answer)

    if torch.cuda.is_available():
        print(
            "\n[INFO] Peak GPU memory: "
            f"{torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB"
        )

    print("\n[SUCCESS] Gemma 4 generation test passed.")


if __name__ == "__main__":
    main()
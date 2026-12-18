"""Standalone demo for loading and merging the Sionna 2.2.1 LoRA adapter on Qwen3.5-4B."""

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = "agam1092005/adaption_sionna_phy_tutorials_docs"


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    # Qwen3.5-4B stores decoder weights under model.language_model.layers.*;
    # AutoModelForImageTextToText is required so PEFT merges all adapter keys.
    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, dtype=torch.float16, device_map={"": "cuda:0"}
    )

    w_before = base_model.model.language_model.layers[0].mlp.gate_proj.weight.detach().clone()
    model = PeftModel.from_pretrained(base_model, ADAPTER).merge_and_unload()
    w_after = model.model.language_model.layers[0].mlp.gate_proj.weight.detach()

    delta = (w_after - w_before).abs().max().item()
    assert delta > 0, "LoRA weights did not merge"
    print(f"LoRA merge verified! Layer 0 gate_proj max weight delta: {delta:.6f}")

    model.eval()
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert 6G wireless communications engineer specializing in NVIDIA Sionna 2.2.1 (PyTorch). "
                "Write complete, self-contained, executable Python code using `import torch` and `import sionna.phy`. "
                "Never use TensorFlow or deprecated Sionna 1.x APIs. Return only Python code inside a ```python block."
            ),
        },
        {
            "role": "user",
            "content": "Simulate an uncoded QPSK link over AWGN at Eb/N0 = 4.0 dB using sionna.phy and print BER.",
        },
    ]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_str, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=600, do_sample=False)
    print(tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()

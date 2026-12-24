"""Qwen, the vision-language model: pictures and a question in, text out."""

import numpy as np
from PIL import Image

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


class Qwen:
    def __init__(self, device="cuda:1", name=MODEL):
        # Slow to load, and only a real run needs them.
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            device = "cpu"
        print(f"Loading {name} on {device}")
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.float32 if device == "cpu" else torch.bfloat16, device_map=device
        )

    def ask(self, images, prompt) -> str:
        """Show Qwen some images, oldest first, and return its reply to the prompt."""
        images = [Image.fromarray(np.asarray(image)) for image in images]
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3.5 thinks out loud without this, Qwen3-VL ignores it
        )
        inputs = self.processor(text=text, images=images, return_tensors="pt").to(self.model.device)
        output = self.model.generate(
            **inputs, max_new_tokens=512, do_sample=True, temperature=1.0, top_p=0.95, top_k=20
        )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]  # what comes after the question
        reply = self.processor.decode(new_tokens, skip_special_tokens=True)
        return reply.split("</think>")[-1].strip()  # leave out any reasoning

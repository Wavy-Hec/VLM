"""Qwen, the vision-language model: pictures and a question in, text out."""

import numpy as np
from PIL import Image

MODEL = "Qwen/Qwen3-VL-8B-Instruct"  # needs 17.5 GB at 16 bits


class Qwen:
    def __init__(self, device=None, name=MODEL, bits=16):
        """Load a model. At 8 or 4 bits it fits a smaller GPU, but its answers can change."""
        # Slow to load, and only a real run needs them.
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        if device is None:
            gpus = torch.cuda.device_count()
            # With two GPUs, the simulator has the first one to itself.
            device = f"cuda:{gpus - 1}" if gpus else "cpu"
        compression = None
        if bits < 16:
            compression = BitsAndBytesConfig(
                load_in_8bit=bits == 8,
                load_in_4bit=bits == 4,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        print(f"Loading {name} on {device} at {bits} bits")
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, dtype=torch.bfloat16, device_map=device, quantization_config=compression
        )

    def ask(self, images, prompt, vary=True) -> str:
        """Show Qwen some images, oldest first, and return its reply to the prompt.

        Its replies vary from one time to the next. With vary=False it always picks the likeliest
        next word instead, so the same question gets the same answer.
        """
        images = [Image.fromarray(np.asarray(image)) for image in images]
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # Qwen3.5 thinks out loud without this, Qwen3-VL ignores it
        )
        inputs = self.processor(text=text, images=images, return_tensors="pt").to(self.model.device)
        if vary:
            settings = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
        else:
            # The Nones switch off Qwen's own defaults, which only matter with randomness.
            settings = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        output = self.model.generate(**inputs, max_new_tokens=512, **settings)
        new_tokens = output[0, inputs["input_ids"].shape[1] :]  # what comes after the question
        reply = self.processor.decode(new_tokens, skip_special_tokens=True)
        return reply.split("</think>")[-1].strip()  # leave out any reasoning

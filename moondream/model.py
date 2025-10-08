#this uses the moondream model for image captioning and querying
#follow the documentation at "docs.moondream.ai"

from io import BytesIO

import torch
from PIL import Image
from transformers import AutoModelForCausalLM


class model:
    def __init__(self):
        #sets up the model, currently using vikhyatk/moondream2

        self.model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2",
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda",  # "cuda" on Nvidia GPUs or mps for Apple silicon
        )

        # compiling makes it faster
        self.model.compile()

    def answer(self, image_bytes: bytes, prompt: str) -> str:
        if not image_bytes:
            raise ValueError("image_bytes cannot be empty")
        if not prompt:
            raise ValueError("prompt cannot be empty")

        with Image.open(BytesIO(image_bytes)) as image:
            reply = self.model.query(
                image,
                prompt,
                settings=None,
                reasoning=True,
            )

        return reply

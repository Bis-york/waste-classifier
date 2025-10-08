#this uses the moondream model for image captioning and querying
#follow the documentation at "docs.moondream.ai"

from io import BytesIO
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM


class model:
    def __init__(self):
        #sets up the model, currently using vikhyatk/moondream2

        self.model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="cuda",
        )

        # compiling makes it faster
        self.model.compile()

    def _extract_answer_text(self, raw_output: Any) -> str:
        if isinstance(raw_output, str):
            return raw_output

        if isinstance(raw_output, dict):
            answer = raw_output.get("answer")
            if isinstance(answer, str):
                return answer
            if isinstance(answer, dict):
                text_value = answer.get("text")
                if isinstance(text_value, str):
                    return text_value

            text_field = raw_output.get("text")
            if isinstance(text_field, str):
                return text_field

        text_attr = getattr(raw_output, "text", None)
        if isinstance(text_attr, str):
            return text_attr

        return str(raw_output)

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

        return self._extract_answer_text(reply)

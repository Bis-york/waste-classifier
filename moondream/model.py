#this uses the moondream model for image captioning and querying
#follow the documentation at "docs.moondream.ai"

from transformers import AutoModelForCausalLM
from PIL import Image
import torch


class model:
    def __init__(self):
        #sets up the model, currently using vikhyatk/moondream2

        # load the model
        self.model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2",
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda", # "cuda" on Nvidia GPUs or mps for regular users
        )

        # compiling makes it faster
        self.model.compile()

    def generate_caption(self, image_path, length, settings):
        # generates a caption for the given image using the model.

        # load the image
        image = Image.open(image_path)

        # generate the caption
        caption = self.model.caption(
            image,
            length=length,
            settings=settings
        )

        return caption

    def query_model(self, image_path, prompt, settings=None):
        # query the model

        # load the image
        image = Image.open(image_path)

        # this is the query
        query = self.model.query(
            image,
            prompt,
            settings,
            reasoning=True
        )

        return query

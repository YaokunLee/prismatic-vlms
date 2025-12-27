import logging
from pathlib import Path
from typing import List, Optional

import torch
from PIL import Image

from vlmeval.vlm.base import BaseModel

from prismatic.models.materialize import (
    get_llm_backbone_and_tokenizer,
    get_vision_backbone_and_transform,
)
from prismatic.models.vlms.prismatic import PrismaticVLM


class PrismaticVLMEvalModel(BaseModel):
    """
    Minimal VLMEvalKit adapter for Prismatic.
    Implements generate_inner so it can be loaded as a custom model class.
    """

    MODEL_REGISTRY = {}
    MODEL_NAME = "prismatic-custom"
    is_multimodal = True
    INTERLEAVE = False

    def __init__(
        self,
        checkpoint: str,
        model_id: str,
        vision_backbone_id: str,
        llm_backbone_id: str,
        arch_specifier: str = "gelu-mlp",
        image_resize_strategy: str = "resize-crop",
        device: str = "cuda",
        max_new_tokens: int = 32,
        do_sample: bool = False,
        temperature: float = 0.7,
        mixed_precision: bool = True,
    ):
        super().__init__()

        vision_backbone, image_transform = get_vision_backbone_and_transform(
            vision_backbone_id, image_resize_strategy
        )
        llm_backbone, _ = get_llm_backbone_and_tokenizer(
            llm_backbone_id, inference_mode=True
        )

        vlm = PrismaticVLM.from_pretrained(
            pretrained_checkpoint=Path(checkpoint),
            model_id=model_id,
            vision_backbone=vision_backbone,
            llm_backbone=llm_backbone,
            arch_specifier=arch_specifier,
            enable_mixed_precision_training=mixed_precision,
        )

        self.vlm = vlm.to(device).eval()
        self.image_transform = image_transform
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature

    @torch.inference_mode()
    def generate_inner(self, message: List[dict], dataset: Optional[str] = None) -> str:
        prompt, image = self.message_to_promptimg(message, dataset=dataset)
        if image is None:
            raise ValueError("No image provided to PrismaticVLMEvalModel.")

        pixel_values = self._prepare_pixels(image)
        prompt_text = self._build_prompt_text(prompt)

        outputs = self.vlm.generate_batch(
            pixel_values=pixel_values,
            texts=[prompt_text],
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            temperature=self.temperature,
        )
        return outputs[0] if outputs else ""

    def _prepare_pixels(self, image_path: str) -> torch.Tensor:
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            logging.exception("Failed to load image %s", image_path)
            raise exc

        pixels = self.image_transform(image).unsqueeze(0).to(self.device)
        return pixels

    def _build_prompt_text(self, question: str) -> str:
        builder = self.vlm.get_prompt_builder()
        builder.add_turn("human", f"<image>\n{question}")
        return builder.get_prompt()

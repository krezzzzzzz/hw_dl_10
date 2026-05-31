from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hw.constants import IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN, IGNORE_INDEX
from hw.dataset import MathVQASample

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ProcessorConfig:
    image_size: int = 224
    num_tiles: int = 1
    tile_overlap: float = 0.0
    num_image_tokens: int = 49
    max_length: int = 512
    ignore_index: int = IGNORE_INDEX


class MathVLMProcessor:
    """Builds model inputs from MathVQASample.

    The processor owns all text/image preprocessing that must be deterministic
    across train and inference.
    """

    def __init__(self, tokenizer: Any, config: ProcessorConfig | None = None) -> None:
        self.tokenizer = tokenizer
        self.config = config or ProcessorConfig()

    def _resize_square(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        size = self.config.image_size
        return image.resize((size, size), Image.BICUBIC)

    def _split_tiles(self, image: Image.Image) -> list[Image.Image]:
        image = image.convert("RGB")
        if self.config.num_tiles <= 1:
            return [self._resize_square(image)]

        grid = int(math.ceil(math.sqrt(self.config.num_tiles)))
        size = self.config.image_size
        resized = image.resize((size * grid, size * grid), Image.BICUBIC)
        overlap_px = int(self.config.tile_overlap * size)
        step = max(1, size - overlap_px)
        tiles: list[Image.Image] = []
        for row in range(grid):
            for col in range(grid):
                if len(tiles) >= self.config.num_tiles:
                    break
                left = min(col * step, resized.width - size)
                top = min(row * step, resized.height - size)
                tiles.append(resized.crop((left, top, left + size, top + size)))
        return tiles

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = torch.from_numpy(arr).permute(2, 0, 1)
        mean = torch.tensor(_IMAGENET_MEAN, dtype=arr.dtype).view(3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, dtype=arr.dtype).view(3, 1, 1)
        return (arr - mean) / std

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Convert image to tensor with shape [num_tiles, 3, image_size, image_size]."""
        tiles = self._split_tiles(image)
        return torch.stack([self._to_tensor(tile) for tile in tiles])

    def build_prompt(self, sample: MathVQASample, include_answer: bool) -> str:
        """Build a text prompt with visual special tokens and options."""
        image_tokens = " ".join([IMAGE_TOKEN] * self.config.num_image_tokens)
        options_text = "\n".join(sample.options)
        prompt = (
            f"{IMAGE_START_TOKEN} {image_tokens} {IMAGE_END_TOKEN}\n"
            f"Вопрос: {sample.question}\n"
            f"Варианты:\n{options_text}\n"
            "Ответ:"
        )
        if include_answer:
            prompt += f" {sample.answer}"
        return prompt

    def _encode(self, text: str) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.config.max_length,
        )
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(encoded["attention_mask"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def tokenize_sample(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        """Return input_ids, attention_mask and labels for one sample."""
        full_prompt = self.build_prompt(sample, include_answer=True)
        prompt_only = self.build_prompt(sample, include_answer=False)

        full = self._encode(full_prompt)
        prompt = self._encode(prompt_only)

        labels = full["input_ids"].clone()
        prompt_len = min(prompt["input_ids"].shape[0], labels.shape[0])
        labels[:prompt_len] = self.config.ignore_index

        return {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "labels": labels,
        }

    def __call__(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        item = self.tokenize_sample(sample)
        item["pixel_values"] = self.preprocess_image(sample.image)
        return item

    def collate(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Pad text fields and stack pixel_values."""
        pad_id = self.tokenizer.pad_token_id
        ignore_index = self.config.ignore_index

        max_len = max(item["input_ids"].shape[0] for item in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for item in batch:
            seq_len = item["input_ids"].shape[0]
            pad_len = max_len - seq_len
            input_ids.append(
                F.pad(item["input_ids"], (0, pad_len), value=pad_id)
            )
            attention_mask.append(
                F.pad(item["attention_mask"], (0, pad_len), value=0)
            )
            labels.append(
                F.pad(item["labels"], (0, pad_len), value=ignore_index)
            )

        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
            "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        }

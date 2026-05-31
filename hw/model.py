from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vision_hidden_size: int
    text_hidden_size: int
    num_image_tokens: int
    image_token_id: int


class VisionToTextAdapter(nn.Module):
    """Maps vision encoder hidden states to LLM embedding space."""

    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        num_image_tokens: int,
    ) -> None:
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.text_hidden_size = text_hidden_size
        self.num_image_tokens = num_image_tokens

        self.norm = nn.LayerNorm(vision_hidden_size)
        self.fc1 = nn.Linear(vision_hidden_size, text_hidden_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(text_hidden_size, text_hidden_size)

    def forward(self, vision_hidden_states: torch.Tensor) -> torch.Tensor:
        """Return visual embeddings [B, num_image_tokens, text_hidden_size]."""
        x = self.norm(vision_hidden_states)
        x = self.fc2(self.act(self.fc1(x)))
        x = x.transpose(1, 2)
        x = F.interpolate(x, size=self.num_image_tokens, mode="linear", align_corners=False)
        return x.transpose(1, 2)


def merge_visual_embeddings(
    input_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    visual_embeds: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Replace embeddings at <image> token positions with visual embeddings."""
    merged = input_embeds.clone()
    batch_size = input_ids.shape[0]
    for batch_idx in range(batch_size):
        positions = (input_ids[batch_idx] == image_token_id).nonzero(as_tuple=True)[0]
        for token_idx, pos in enumerate(positions):
            merged[batch_idx, pos] = visual_embeds[batch_idx, token_idx]
    return merged


class MathVLM(nn.Module):
    """Thin wrapper around vision encoder, adapter and language model.

    In Track A/B, vision encoder and LLM should be frozen; adapter trainable.
    """

    def __init__(self, vision_encoder: nn.Module, language_model: nn.Module, config: ModelConfig) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.language_model = language_model
        self.config = config
        self.adapter = VisionToTextAdapter(
            vision_hidden_size=config.vision_hidden_size,
            text_hidden_size=config.text_hidden_size,
            num_image_tokens=config.num_image_tokens,
        )

    def freeze_backbones(self) -> None:
        """Freeze vision encoder and language model parameters."""
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.language_model.parameters():
            p.requires_grad = False

    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size, num_tiles, channels, height, width = pixel_values.shape
        flat_pixels = pixel_values.view(batch_size * num_tiles, channels, height, width)
        vision_outputs = self.vision_encoder(pixel_values=flat_pixels)
        hidden_states = (
            vision_outputs.last_hidden_state
            if hasattr(vision_outputs, "last_hidden_state")
            else vision_outputs[0]
        )
        tile_embeds = self.adapter(hidden_states)
        if num_tiles == 1:
            return tile_embeds

        tokens_per_tile = tile_embeds.shape[1]
        tile_embeds = tile_embeds.view(batch_size, num_tiles * tokens_per_tile, -1)
        merged = tile_embeds.transpose(1, 2)
        merged = F.interpolate(merged, size=self.config.num_image_tokens, mode="linear", align_corners=False)
        return merged.transpose(1, 2)

    def _build_inputs_embeds(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        visual_embeds = self._encode_images(batch["pixel_values"])
        text_embeds = self.language_model.get_input_embeddings()(batch["input_ids"])
        return merge_visual_embeddings(
            text_embeds,
            batch["input_ids"],
            visual_embeds,
            self.config.image_token_id,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        """Forward pass with loss."""
        inputs_embeds = self._build_inputs_embeds(batch)
        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

    @torch.no_grad()
    def generate(self, batch: dict[str, torch.Tensor], **generation_kwargs: Any) -> torch.Tensor:
        """Generate answer token ids."""
        inputs_embeds = self._build_inputs_embeds(batch)
        return self.language_model.generate(
            input_ids=batch["input_ids"],
            inputs_embeds=inputs_embeds,
            attention_mask=batch["attention_mask"],
            **generation_kwargs,
        )

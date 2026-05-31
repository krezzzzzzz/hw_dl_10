from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from hw.constants import IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN
from hw.dataset import MathVQADataset
from hw.model import MathVLM, ModelConfig
from hw.processor import MathVLMProcessor, ProcessorConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name in {"cuda", "mps"} and torch.backends.mps.is_available():
        return torch.device("mps")
    if device_name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = mapping.get(dtype_name, torch.float32)
    if device.type == "mps" and dtype == torch.bfloat16:
        return torch.float16
    return dtype


class TinyVisionEncoder(nn.Module):
    def __init__(self, hidden_size: int = 768) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        features = self.proj(pixel_values)
        batch, channels, height, width = features.shape
        hidden = features.flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=hidden)


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size: int = 4096, hidden_size: int = 256) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        if inputs_embeds is None:
            inputs_embeds = self.embed(input_ids)
        logits = self.lm_head(inputs_embeds)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        max_new_tokens: int = 32,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        **_: Any,
    ) -> torch.Tensor:
        generated = inputs_embeds
        attn = attention_mask
        batch_size = inputs_embeds.shape[0]
        finished = torch.zeros(batch_size, dtype=torch.bool, device=inputs_embeds.device)
        last_ids = torch.zeros(batch_size, dtype=torch.long, device=inputs_embeds.device)

        for _ in range(max_new_tokens):
            logits = self.lm_head(generated)
            next_ids = logits[:, -1, :].argmax(dim=-1)
            last_ids = torch.where(finished, last_ids, next_ids)
            next_embeds = self.embed(next_ids).unsqueeze(1)
            generated = torch.cat([generated, next_embeds], dim=1)
            attn = torch.cat([attn, torch.ones((batch_size, 1), device=attn.device, dtype=attn.dtype)], dim=1)
            finished = finished | (next_ids == eos_token_id)
            if finished.all():
                break

        token_ids = []
        for idx in range(batch_size):
            seq_len = int(attn[idx].sum().item())
            ids = last_ids.new_zeros(seq_len + max_new_tokens)
            ids[:seq_len] = 0
            ids[seq_len] = last_ids[idx]
            token_ids.append(ids)
        max_len = max(t.shape[0] for t in token_ids)
        out = last_ids.new_zeros(batch_size, max_len)
        for idx, ids in enumerate(token_ids):
            out[idx, : ids.shape[0]] = ids
        return out


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, IMAGE_TOKEN: 2, IMAGE_START_TOKEN: 3, IMAGE_END_TOKEN: 4}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for token in text.replace("\n", " ").split():
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
            ids.append(self.vocab[token])
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _build_tiny_stack(config: dict[str, Any]) -> tuple[MathVLM, Any, MathVLMProcessor]:
    proc_cfg = config["processor"]
    tokenizer = TinyTokenizer()
    processor = MathVLMProcessor(
        tokenizer=tokenizer,
        config=ProcessorConfig(
            image_size=proc_cfg["image_size"],
            num_tiles=proc_cfg.get("num_tiles", 1),
            tile_overlap=proc_cfg.get("tile_overlap", 0.0),
            num_image_tokens=proc_cfg["num_image_tokens"],
            max_length=proc_cfg["max_length"],
            ignore_index=proc_cfg.get("ignore_index", -100),
        ),
    )
    vision_encoder = TinyVisionEncoder(hidden_size=768)
    language_model = TinyLanguageModel(vocab_size=4096, hidden_size=256)
    model_cfg = ModelConfig(
        vision_hidden_size=768,
        text_hidden_size=256,
        num_image_tokens=proc_cfg["num_image_tokens"],
        image_token_id=tokenizer.vocab[IMAGE_TOKEN],
    )
    return MathVLM(vision_encoder, language_model, model_cfg), tokenizer, processor


def _build_hf_stack(config: dict[str, Any]) -> tuple[MathVLM, Any, MathVLMProcessor]:
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    model_cfg = config["model"]
    proc_cfg = config["processor"]

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["language_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    special_tokens = {
        "additional_special_tokens": [IMAGE_TOKEN, IMAGE_START_TOKEN, IMAGE_END_TOKEN],
    }
    tokenizer.add_special_tokens(special_tokens)

    vision_encoder = AutoModel.from_pretrained(model_cfg["vision_encoder"])
    language_model = AutoModelForCausalLM.from_pretrained(model_cfg["language_model"])
    language_model.resize_token_embeddings(len(tokenizer))

    load_adapter_path = model_cfg.get("load_adapter_path")
    processor = MathVLMProcessor(
        tokenizer=tokenizer,
        config=ProcessorConfig(
            image_size=proc_cfg["image_size"],
            num_tiles=proc_cfg.get("num_tiles", 1),
            tile_overlap=proc_cfg.get("tile_overlap", 0.0),
            num_image_tokens=proc_cfg["num_image_tokens"],
            max_length=proc_cfg["max_length"],
            ignore_index=proc_cfg.get("ignore_index", -100),
        ),
    )
    vlm_config = ModelConfig(
        vision_hidden_size=vision_encoder.config.hidden_size,
        text_hidden_size=language_model.config.hidden_size,
        num_image_tokens=proc_cfg["num_image_tokens"],
        image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_TOKEN),
    )
    model = MathVLM(vision_encoder, language_model, vlm_config)

    if load_adapter_path and Path(load_adapter_path).exists():
        path = Path(load_adapter_path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            adapter_state = load_file(str(path))
        else:
            adapter_state = torch.load(path, map_location="cpu", weights_only=True)
        model.adapter.load_state_dict(adapter_state)

    return model, tokenizer, processor


def _save_adapter(model: MathVLM, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = model.adapter.state_dict()
    if out.suffix == ".safetensors":
        from safetensors.torch import save_file

        save_file(state, str(out))
    else:
        torch.save(state, out)


def train_one_step(model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer) -> float:
    """Run one optimization step and return scalar loss."""
    model.train()
    outputs = model(batch)
    loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
    if not torch.isfinite(loss):
        raise FloatingPointError("Loss is not finite")
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach().cpu().item())


def run_training(config: dict[str, Any], fast_train: bool = False) -> None:
    """Main training entry point."""
    trainer_cfg = config["trainer"]
    data_cfg = config["data"]
    model_cfg = config["model"]

    device = resolve_device(trainer_cfg.get("device", "cpu"))
    dtype = resolve_dtype(trainer_cfg.get("dtype", "float32"), device)
    if device.type == "mps":
        dtype = torch.float32

    if model_cfg.get("vision_encoder") == "tiny/local-or-mocked":
        model, _tokenizer, processor = _build_tiny_stack(config)
    else:
        model, _tokenizer, processor = _build_hf_stack(config)

    if model_cfg.get("freeze_vision", True) or model_cfg.get("freeze_llm", True):
        model.freeze_backbones()

    model.to(device=device, dtype=dtype)

    dataset = MathVQADataset(
        manifest_path=data_cfg["train_manifest"],
        split=data_cfg.get("split", "train"),
        max_samples=data_cfg.get("max_samples"),
    )
    if len(dataset) == 0:
        raise ValueError("Training dataset is empty")

    loader = DataLoader(
        dataset,
        batch_size=trainer_cfg.get("local_batch_size", 1),
        shuffle=True,
        num_workers=trainer_cfg.get("num_workers", 0),
        collate_fn=lambda samples: processor.collate([processor(sample) for sample in samples]),
        generator=torch.Generator().manual_seed(int(config.get("seed", 42))),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(trainer_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(trainer_cfg.get("weight_decay", 0.0)),
    )

    local_batch_size = trainer_cfg.get("local_batch_size", 1)
    global_batch_size = trainer_cfg.get("global_batch_size", local_batch_size)
    grad_accum_steps = max(1, math.ceil(global_batch_size / max(1, local_batch_size)))

    max_steps = trainer_cfg.get("max_steps")
    if fast_train:
        max_steps = min(int(max_steps or 3), 3)

    step = 0
    accum_count = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=max_steps, desc="train", disable=max_steps is None)

    while True:
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            model.train()
            outputs = model(batch)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                continue

            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            accum_count += 1

            if accum_count >= grad_accum_steps:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.05)
                grads_ok = torch.isfinite(torch.tensor(float(grad_norm)))
                if grads_ok and all(
                    p.grad is None or torch.isfinite(p.grad).all() for p in trainable_params
                ):
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

            step += 1
            progress.update(1)
            progress.set_postfix(loss=float(loss.detach().cpu().item()))

            if max_steps is not None and step >= max_steps:
                progress.close()
                save_path = trainer_cfg.get("save_checkpoint_path")
                if save_path:
                    _save_adapter(model, save_path)
                return

        if max_steps is None:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fast-train", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    run_training(config, fast_train=args.fast_train)


if __name__ == "__main__":
    main()

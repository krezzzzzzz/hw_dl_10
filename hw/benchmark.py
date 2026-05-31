from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
import yaml

from hw.constants import CHOICES, IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN
from hw.dataset import MathVQADataset
from hw.model import MathVLM, ModelConfig
from hw.processor import MathVLMProcessor, ProcessorConfig


def normalize_text(text: str) -> str:
    """Simple normalization for free-form answers."""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_mc_answer(text: str, choices: tuple[str, ...] = CHOICES) -> str | None:
    """Extract multiple-choice answer letter from model output."""
    upper = text.strip().upper()
    patterns = [
        r"(?:ANSWER|ОТВЕТ)\s*:?\s*\(?([A-E])\)?",
        r"CORRECT\s+ANSWER\s+IS\s+\(?([A-E])\)?",
        r"\(([A-E])\)",
        r"^([A-E])\)?(?:\s|$|[.,!])",
        r"\b([A-E])\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, upper)
        if match and match.group(1) in choices:
            return match.group(1)
    return None


def build_benchmark_prompt(question: str, options: list[str]) -> str:
    """Build prompt for multiple-choice visual math evaluation."""
    options_text = "\n".join(options)
    return (
        "Реши визуально-математическую задачу. "
        "Выбери один вариант ответа и в конце напиши только букву.\n\n"
        f"Вопрос: {question}\n"
        f"Варианты:\n{options_text}\n"
        "Ответ:"
    )


def compute_accuracy(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute overall and per-subject accuracy from prediction rows."""
    if not rows:
        return {"overall": 0.0}

    total = len(rows)
    correct = sum(int(r.get("prediction") == r.get("answer")) for r in rows)
    metrics = {"overall": correct / total}

    subjects = sorted({r.get("subject", "unknown") for r in rows})
    for subject in subjects:
        sub_rows = [r for r in rows if r.get("subject", "unknown") == subject]
        sub_correct = sum(int(r.get("prediction") == r.get("answer")) for r in sub_rows)
        metrics[f"subject/{subject}"] = sub_correct / max(1, len(sub_rows))
    return metrics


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


def _load_hf_stack(config: dict[str, Any]) -> tuple[Any, Any, MathVLMProcessor, ModelConfig]:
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

    adapter_path = model_cfg.get("adapter_path")
    if adapter_path and Path(adapter_path).exists():
        path = Path(adapter_path)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            adapter_state = load_file(str(path))
        else:
            adapter_state = torch.load(path, map_location="cpu", weights_only=True)
        model.adapter.load_state_dict(adapter_state)

    return model, tokenizer, processor, vlm_config


def run_benchmark(config: dict[str, Any], toy: bool = False) -> dict[str, float]:
    """Run evaluation loop."""
    if toy:
        config = dict(config)
        config["data"] = dict(config["data"])
        config["data"]["eval_manifest"] = "assets/toy_math_vqa/manifest.jsonl"
        config["data"]["split"] = "dev"

    infer_cfg = config["inference"]
    data_cfg = config["data"]
    device = resolve_device(infer_cfg.get("device", "cpu"))
    dtype = resolve_dtype(infer_cfg.get("dtype", "float32"), device)
    if device.type == "mps":
        dtype = torch.float32

    model, tokenizer, processor, _ = _load_hf_stack(config)
    model.to(device=device, dtype=dtype)
    model.eval()

    dataset = MathVQADataset(
        manifest_path=data_cfg["eval_manifest"],
        split=data_cfg.get("split", "dev"),
        max_samples=data_cfg.get("max_samples"),
    )

    rows: list[dict[str, Any]] = []
    for sample in dataset:
        image_tokens = " ".join([IMAGE_TOKEN] * processor.config.num_image_tokens)
        options_text = "\n".join(sample.options)
        prompt = (
            f"{IMAGE_START_TOKEN} {image_tokens} {IMAGE_END_TOKEN}\n"
            f"{build_benchmark_prompt(sample.question, sample.options)}"
        )
        encoded = processor._encode(prompt)
        batch = processor.collate(
            [
                {
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "labels": encoded["input_ids"],
                    "pixel_values": processor.preprocess_image(sample.image),
                }
            ]
        )
        batch = {key: value.to(device) for key, value in batch.items()}

        generated = model.generate(
            batch,
            max_new_tokens=infer_cfg.get("max_new_tokens", 64),
            temperature=infer_cfg.get("temperature", 0.0),
            do_sample=infer_cfg.get("do_sample", False),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        prompt_len = batch["input_ids"].shape[1]
        if generated.shape[1] <= prompt_len:
            new_tokens = generated[0]
        else:
            new_tokens = generated[0, prompt_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        prediction = parse_mc_answer(text)

        rows.append(
            {
                "id": sample.id,
                "question": sample.question,
                "answer": sample.answer,
                "prediction": prediction,
                "raw_output": text,
                "subject": sample.subject,
            }
        )

    output_path = infer_cfg.get("output_path")
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return compute_accuracy(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    metrics = run_benchmark(config, toy=args.toy)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

# Report

## Track

Выбранный трек:

```text
B — Small GPU (локально на Mac M3 Pro, device: MPS)
```

## Что реализовано

- dataset.py
- processor.py
- model.py
- train.py
- benchmark.py

## Конфигурация

```text
config path: configs/track_b_m3.yaml
seed: 42
device: mps (Apple M3 Pro)
dtype: float32
max_steps: 300
batch size: local=1, global=8 (gradient accumulation)
learning_rate: 1e-5
dataset: assets/math_vqa_medium/manifest.jsonl (180 train samples)
models: google/vit-base-patch16-224 + Qwen/Qwen2-0.5B-Instruct
checkpoint: artifacts/adapter.safetensors
```

## Результаты

```text
public tests: 14/14 passed (pytest -q tests_public)
train loss: ~1.54 (final step, 300 steps, finite)
benchmark accuracy: 42.5% overall on math_vqa_medium dev (40 samples)
  - subject/algebra: 20%
  - subject/coordinate_geometry: 80%
  - subject/geometry: 46.7%
  - subject/linear_algebra: 40%
  - subject/plots: 30%
```

## Использованные ресурсы

```text
CPU/GPU: Apple M3 Pro, MPS backend
VRAM: unified memory (~18 GB), модель ViT-base + Qwen2-0.5B + adapter
время обучения: ~55 сек (300 steps)
время benchmark: ~63 сек (40 dev samples)
```

## Анализ ошибок

Приведите 3 ошибки модели:

1. **Графики (algebra):** `medium_dev_0000` — прямая y=x+3, при x=2 ответ D (5), модель предсказала C (2). Модель «угадала» число из вариантов, не прочитав график.
2. **Столбчатые диаграммы (plots):** `medium_dev_0001` — значение столбца Q, gold A, prediction B. Модель часто галлюцинирует посторонний текст после ответа (вопросы про страны, температуру).
3. **Геометрия (geometry):** `medium_dev_0004` — треугольник 9-12-?, gold A (15), prediction B (16). Модель начинает писать Python-код с теоремой Пифагора, но выбирает неверный вариант.

## Комментарии

Я решил вперрвые попробовать сделать обучение локально на маке, чтобы протестировать его возможности. Но оказлось на маке нет типичного cude, поэтому пришлось перестроить проект под другую архитекутру MPS.

Самым сложным оказалась стабильность обучения на MPS: без gradient clipping (0.05) и пониженного LR loss становился NaN около шага 57. Также пришлось заменить `adaptive_avg_pool1d` на `F.interpolate` из-за ограничений MPS (197 ViT-токенов → 49 image tokens).

Для улучшения: больше шагов обучения, rank adapter, tile-based preprocessing (num_tiles=4), SFT с LoRA (Track C). Качество 42.5% на synthetic medium — ожидаемо для adapter-only за 300 steps без LoRA.

## Критерии оценивания

См. файл `[GRADING.md](GRADING.md)`.
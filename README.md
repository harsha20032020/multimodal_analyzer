# multimodal-analyzer

Small library for running researcher-defined experiments over **text**, **images**, or **videos**, returning **structured JSON outputs** that match a schema you specify.

Built on the same stack as the WhatsApp_Project setup that ships in this repo:

- [vLLM 0.6.3](https://github.com/vllm-project/vllm) for text inference (brings torch 2.4.0)
- [transformers 4.51.3](https://github.com/huggingface/transformers) for image (Gemma 3) and video (Qwen2.5-VL) inference
- [lm-format-enforcer 0.10.11](https://github.com/noamgat/lm-format-enforcer) to guarantee outputs match a JSON schema
- [pydantic 2](https://docs.pydantic.dev/) for experiment validation

## Install

**Python 3.10 required** (vllm 0.6.3 wheels are built for 3.10).

### Order matters!

vllm must be installed **first with its deps** (it pins torch==2.4.0, msgspec, ray, xformers, etc.).
Then transformers and lm-format-enforcer are upgraded on top.

```bash
cd multimodal-analyzer
uv venv --python 3.10 .venv
source .venv/bin/activate

# Step 1: vllm with all its dependencies (pulls torch==2.4.0)
uv pip install vllm==0.6.3

# Step 2: override transformers + lm-format-enforcer to compatible versions
uv pip install transformers==4.51.3 lm-format-enforcer==0.10.11

# Step 3: remaining deps
uv pip install accelerate pydantic pandas pillow tqdm qwen-vl-utils tokenizers

# Step 4: install this library in editable mode
uv pip install -e . --no-deps
```

Alternatively, if the full `requirements.txt` has been tested on your system:

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install vllm==0.6.3
uv pip install -r requirements.txt
uv pip install -e . --no-deps
```

See `requirements.txt` for the exact pinned versions. The known-working triple is:
**vllm 0.6.3 + transformers 4.51.3 + lm-format-enforcer 0.10.11** (Python 3.10, L40S GPUs).

## Concepts

### `Experiment`

An experiment is a `prompt` + `output_schema` pair. The output schema is a JSON schema; generation is constrained at the token level so the model **cannot** produce output that violates it.

```python
from multimodal_analyzer import Experiment

sentiment = Experiment(
    prompt="Classify the sentiment of the text.",
    experiment_name="sentiment",
    output_schema={
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": ["positive", "negative", "neutral"]},
            "confidence": {"type": "number"},
        },
        "required": ["label", "confidence"],
    },
)
```

### Analyzers

Three classes — `TextAnalyzer`, `ImageAnalyzer`, `VideoAnalyzer` — all expose the same shape:

```python
analyzer = TextAnalyzer(model_name=...)
df = analyzer.run(
    texts=[...],            # or image_paths=, video_paths=, or *_folder=
    experiments=[exp1, exp2],
    batch_size=100,
    output_csv="results.csv",   # optional: enables resume + per-batch checkpointing
)
```

The returned `pandas.DataFrame` has one column per experiment (named by `experiment.output_column`, default = experiment name), where each cell is a JSON-serialised dict that matches the schema. On parse failure (rare with format-enforcement, but possible for truncated outputs) the cell holds `{"error": ..., "raw": ...}`.

If `output_csv` is given, the CSV is rewritten after every batch and the run is **resumable** — re-running with the same path skips rows that already have a value for that experiment.

## Quick examples

### Text

```python
from multimodal_analyzer import TextAnalyzer, Experiment

exp = Experiment(prompt=..., experiment_name="news", output_schema=...)
analyzer = TextAnalyzer(model_name="Qwen/Qwen2.5-7B-Instruct")
df = analyzer.run(texts=["...", "..."], experiments=[exp], batch_size=100)
```

### Images

```python
from multimodal_analyzer import ImageAnalyzer

analyzer = ImageAnalyzer(model_name="google/gemma-3-27b-it")
df = analyzer.run(
    images_folder="/path/to/images",
    experiments=[exp],
    batch_size=32,
    output_csv="image_results.csv",
)
```

### Videos

```python
from multimodal_analyzer import VideoAnalyzer

analyzer = VideoAnalyzer(model_name="Qwen/Qwen2.5-VL-32B-Instruct")
df = analyzer.run(
    videos_folder="/path/to/videos",
    experiments=[exp],
    fps=1.0,
    max_pixels=360 * 420,
    output_csv="video_results.csv",
)
```

See `examples/` for runnable scripts and `examples/sample_experiments.py` for prompt/schema patterns ported from the original WhatsApp_Project experiments.

## Batching notes

- **Text**: vLLM batches internally. The `batch_size` argument controls only how many prompts are sent per `generate` call (i.e. checkpoint cadence). 100 is a reasonable default for a 7B model.
- **Images**: Real GPU batch. Default 32 for Gemma-3-27B on a single A100/H100. On OOM the analyzer halves the batch and retries automatically.
- **Videos**: One video at a time by default — VL models can use a lot of memory per video. Tune `max_pixels` and `fps` instead of trying larger batches.

## Layout

```
multimodal-analyzer/
├── multimodal_analyzer/
│   ├── __init__.py        # lazy-imports the analyzers
│   ├── experiment.py      # Experiment + schema validation
│   ├── text_analyzer.py   # vLLM
│   ├── image_analyzer.py  # transformers (Gemma 3 by default)
│   ├── video_analyzer.py  # transformers (Qwen2.5-VL by default)
│   └── utils.py
├── examples/
│   ├── sample_experiments.py
│   ├── run_text.py
│   ├── run_images.py
│   └── run_videos.py
├── requirements.txt
├── setup.py
└── README.md
```

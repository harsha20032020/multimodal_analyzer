"""multimodal-analyzer: experiment-driven text/image/video analysis with vLLM + lm-format-enforcer.

Typical usage::

    from multimodal_analyzer import Experiment, TextAnalyzer

    sentiment = Experiment(
        prompt="Classify the sentiment of the text.",
        experiment_name="sentiment",
        output_schema={
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": ["positive", "negative", "neutral"]}
            },
            "required": ["label"],
        },
    )

    analyzer = TextAnalyzer(model_name="Qwen/Qwen2.5-7B-Instruct")
    df = analyzer.run(texts=["I love it", "I hate it"], experiments=[sentiment])
"""

from .experiment import Experiment, ExperimentSchema

__all__ = ["Experiment", "ExperimentSchema"]


# Analyzer classes are imported lazily so importing multimodal_analyzer doesn't
# require torch/vllm/transformers when the user only wants to define an
# Experiment (e.g. on a CPU-only machine).

def __getattr__(name: str):  # pragma: no cover - thin lazy loader
    if name == "TextAnalyzer":
        from .text_analyzer import TextAnalyzer
        return TextAnalyzer
    if name == "ImageAnalyzer":
        from .image_analyzer import ImageAnalyzer
        return ImageAnalyzer
    if name == "VideoAnalyzer":
        from .video_analyzer import VideoAnalyzer
        return VideoAnalyzer
    raise AttributeError(f"module 'multimodal_analyzer' has no attribute {name!r}")

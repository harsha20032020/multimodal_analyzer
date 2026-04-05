"""Video analyzer — mirrors `video_inference_scale/process_videos.py`.

Uses Qwen2_5_VLForConditionalGeneration + transformers + qwen_vl_utils +
lm-format-enforcer prefix function. One video at a time (the original
script processes sequentially because VL models use a lot of memory per
video).
"""

from __future__ import annotations

import gc
import glob
import json
import os
from typing import Iterable, List, Optional, Sequence

import pandas as pd
import torch
from lmformatenforcer.integrations.transformers import (
    build_token_enforcer_tokenizer_data,
    build_transformers_prefix_allowed_tokens_fn,
)
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .experiment import Experiment

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_VIDEO_EXTENSIONS = (
    "*.mp4", "*.avi", "*.mkv", "*.mov", "*.wmv", "*.flv", "*.webm",
)


def discover_videos(folder: str, extensions: Sequence[str] = DEFAULT_VIDEO_EXTENSIONS) -> List[str]:
    paths: List[str] = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(folder, ext)))
        paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(set(paths))


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class VideoAnalyzer:
    """Run experiments over a list of video paths or a folder."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-32B-Instruct",
        cache_dir: Optional[str] = None,
        torch_dtype=torch.bfloat16,
        device_map: str = "auto",
    ):
        self.model_name = model_name
        print(f"[VideoAnalyzer] Loading model: {model_name}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            cache_dir=cache_dir,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_name, cache_dir=cache_dir, use_fast=True
        )
        print("[VideoAnalyzer] Model ready")

    def _process_single_video(
        self,
        video_path: str,
        experiment: Experiment,
        max_new_tokens: int,
        max_pixels: int,
        fps: float,
    ) -> Optional[str]:
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as e:
            raise ImportError(
                "VideoAnalyzer needs qwen-vl-utils: pip install qwen-vl-utils"
            ) from e

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": video_path,
                            "max_pixels": max_pixels,
                            "fps": fps,
                        },
                        {"type": "text", "text": experiment.prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.DEVICE)

            parser = experiment.get_schema_parser()
            prefix_func = build_transformers_prefix_allowed_tokens_fn(
                build_token_enforcer_tokenizer_data(
                    self.processor.tokenizer, self.model.vocab_size
                ),
                parser,
            )

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    prefix_allowed_tokens_fn=prefix_func,
                    temperature=0.01,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    use_cache=True,
                )
            trimmed = [
                out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            del inputs, generated_ids, trimmed
            clear_memory()
            return output_text
        except Exception as e:
            print(f"Error processing video {video_path}: {e}")
            clear_memory()
            return None

    def run(
        self,
        video_paths: Optional[Sequence[str]] = None,
        videos_folder: Optional[str] = None,
        experiments: Iterable[Experiment] = (),
        max_new_tokens: int = 256,
        max_pixels: int = 360 * 420,
        fps: float = 1.0,
        output_csv: Optional[str] = None,
        path_column: str = "video_path",
        checkpoint_every: int = 10,
    ) -> pd.DataFrame:
        if video_paths is None and videos_folder is None:
            raise ValueError("Pass either video_paths or videos_folder")
        if video_paths is None:
            video_paths = discover_videos(videos_folder)
        video_paths = sorted(set(video_paths))
        print(f"Found {len(video_paths)} videos")

        experiments = list(experiments)
        if output_csv and os.path.exists(output_csv):
            df = pd.read_csv(output_csv)
            new = [p for p in video_paths if p not in set(df[path_column])]
            if new:
                df = pd.concat([df, pd.DataFrame({path_column: new})], ignore_index=True)
        else:
            df = pd.DataFrame({path_column: video_paths})

        for exp in experiments:
            col = exp.output_column
            if col not in df.columns:
                df[col] = pd.NA

            mask = df[col].isna()
            todo = df.loc[mask, path_column].tolist()
            if not todo:
                print(f"[VideoAnalyzer] {exp.name}: nothing to do")
                continue
            print(f"[VideoAnalyzer] {exp.name}: {len(todo)} videos remaining")

            for i, vp in enumerate(tqdm(todo, desc=exp.name)):
                try:
                    decoded_text = self._process_single_video(
                        video_path=vp,
                        experiment=exp,
                        max_new_tokens=max_new_tokens,
                        max_pixels=max_pixels,
                        fps=fps,
                    )
                    if decoded_text is not None:
                        try:
                            parsed = json.loads(decoded_text)
                            df.loc[df[path_column] == vp, col] = json.dumps(parsed)
                        except Exception as e:
                            df.loc[df[path_column] == vp, col] = json.dumps(
                                {"error": str(e), "raw": decoded_text}
                            )
                    else:
                        df.loc[df[path_column] == vp, col] = json.dumps(
                            {"error": "Failed to process video", "raw": None}
                        )
                    if output_csv and (i + 1) % checkpoint_every == 0:
                        tmp = output_csv + ".tmp"
                        df.to_csv(tmp, index=False)
                        os.replace(tmp, output_csv)
                except Exception as e:
                    print(f"Error processing video {vp}: {e}")
                    continue

            if output_csv:
                tmp = output_csv + ".tmp"
                df.to_csv(tmp, index=False)
                os.replace(tmp, output_csv)

        return df

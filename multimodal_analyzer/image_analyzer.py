"""Image analyzer — mirrors `modified_updated_code_images/process_images.py`.

Uses Gemma3ForConditionalGeneration + transformers + lm-format-enforcer
prefix function with the same custom Dataset/collate pattern as the
original script. Wraps it as a library class so researchers can pass
their own Experiments and image paths.
"""

from __future__ import annotations

import gc
import glob
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
import torch
from PIL import Image
from lmformatenforcer.integrations.transformers import (
    build_token_enforcer_tokenizer_data,
    build_transformers_prefix_allowed_tokens_fn,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

from .experiment import Experiment

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.gif", "*.bmp")


def discover_images(folder: str, extensions: Sequence[str] = DEFAULT_IMAGE_EXTENSIONS) -> List[str]:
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


class ImageDataset(Dataset):
    def __init__(self, image_paths, processor, experiment: Experiment):
        self.image_paths = image_paths
        self.processor = processor
        self.experiment = experiment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img_path = self.image_paths[idx]
            image = Image.open(img_path).convert("RGB")
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.experiment.prompt}]}]
            input_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(image, input_text, return_tensors="pt")
            return {
                "input_ids": inputs["input_ids"].squeeze(),
                "attention_mask": inputs["attention_mask"].squeeze(),
                "pixel_values": inputs["pixel_values"].squeeze(),
                "img_path": img_path,
            }
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            return None


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    max_len = max(x["input_ids"].size(0) for x in batch)
    bi, ba, bp, paths = [], [], [], []
    for item in batch:
        ids = item["input_ids"]
        am = item["attention_mask"]
        pad = max_len - ids.size(0)
        if pad > 0:
            ids = torch.cat([ids, torch.zeros(pad, dtype=torch.long)])
            am = torch.cat([am, torch.zeros(pad, dtype=torch.long)])
        bi.append(ids)
        ba.append(am)
        bp.append(item["pixel_values"])
        paths.append(item["img_path"])
    return {
        "input_ids": torch.stack(bi),
        "attention_mask": torch.stack(ba),
        "pixel_values": torch.stack(bp),
        "img_paths": paths,
    }


class ImageAnalyzer:
    """Run experiments over a list of image paths or a folder."""

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    def __init__(
        self,
        model_name: str = "google/gemma-3-27b-it",
        cache_dir: Optional[str] = None,
        torch_dtype=torch.bfloat16,
        device_map: str = "auto",
    ):
        self.model_name = model_name
        print(f"[ImageAnalyzer] Loading model: {model_name}")
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
            cache_dir=cache_dir,
            offload_folder=None,
            offload_state_dict=False,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_name, use_fast=True, cache_dir=cache_dir
        )
        self.processor.tokenizer.padding_side = "left"
        print("[ImageAnalyzer] Model ready")

    def _process_batch_with_retry(
        self,
        batch: Dict,
        prefix_func,
        max_new_tokens: int,
        batch_size: int,
    ):
        try:
            batch_on_device = {
                "input_ids": batch["input_ids"].to(self.DEVICE),
                "attention_mask": batch["attention_mask"].to(self.DEVICE),
                "pixel_values": batch["pixel_values"].to(self.DEVICE),
                "img_paths": batch["img_paths"],
            }
            start_gen = batch_on_device["input_ids"].shape[1]
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=batch_on_device["input_ids"],
                    attention_mask=batch_on_device["attention_mask"],
                    pixel_values=batch_on_device["pixel_values"],
                    max_new_tokens=max_new_tokens,
                    prefix_allowed_tokens_fn=prefix_func,
                    temperature=0.01,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    use_cache=True,
                    return_dict_in_generate=False,
                    output_scores=False,
                )
            decoded = self.processor.batch_decode(
                outputs[:, start_gen:], skip_special_tokens=True
            )
            del outputs
            clear_memory()
            return decoded, batch_on_device["img_paths"]
        except RuntimeError as e:
            if "out of memory" not in str(e):
                raise
            print(f"OOM error with batch size {batch_size}, retrying with smaller batches...")
            clear_memory()
            half = batch_size // 2
            if half < 1:
                raise RuntimeError("Batch size too small to split further") from e
            first = {
                "input_ids": batch["input_ids"][:half],
                "attention_mask": batch["attention_mask"][:half],
                "pixel_values": batch["pixel_values"][:half],
                "img_paths": batch["img_paths"][:half],
            }
            d1, p1 = self._process_batch_with_retry(first, prefix_func, max_new_tokens, half)
            second = {
                "input_ids": batch["input_ids"][half:],
                "attention_mask": batch["attention_mask"][half:],
                "pixel_values": batch["pixel_values"][half:],
                "img_paths": batch["img_paths"][half:],
            }
            d2, p2 = self._process_batch_with_retry(second, prefix_func, max_new_tokens, half)
            return d1 + d2, p1 + p2

    def run(
        self,
        image_paths: Optional[Sequence[str]] = None,
        images_folder: Optional[str] = None,
        experiments: Iterable[Experiment] = (),
        batch_size: int = 32,
        num_workers: int = 2,
        max_new_tokens: int = 256,
        output_csv: Optional[str] = None,
        path_column: str = "image_path",
    ) -> pd.DataFrame:
        if image_paths is None and images_folder is None:
            raise ValueError("Pass either image_paths or images_folder")
        if image_paths is None:
            image_paths = discover_images(images_folder)
        image_paths = sorted(set(image_paths))
        print(f"Found {len(image_paths)} images")

        experiments = list(experiments)
        if output_csv and os.path.exists(output_csv):
            df = pd.read_csv(output_csv)
            new_paths = [p for p in image_paths if p not in set(df[path_column])]
            if new_paths:
                df = pd.concat([df, pd.DataFrame({path_column: new_paths})], ignore_index=True)
        else:
            df = pd.DataFrame({path_column: image_paths})

        for exp in experiments:
            col = exp.output_column
            if col not in df.columns:
                df[col] = pd.NA

            mask = df[col].isna()
            todo = df.loc[mask, path_column].tolist()
            if not todo:
                print(f"[ImageAnalyzer] {exp.name}: nothing to do")
                continue
            print(f"[ImageAnalyzer] {exp.name}: {len(todo)} images remaining")

            dataset = ImageDataset(todo, self.processor, exp)
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=True,
            )

            tokenizer_data = build_token_enforcer_tokenizer_data(
                self.processor.tokenizer, self.model.vocab_size
            )
            prefix_func = build_transformers_prefix_allowed_tokens_fn(
                tokenizer_data, exp.get_schema_parser()
            )

            for batch_idx, batch in enumerate(tqdm(loader, desc=exp.name)):
                if batch is None:
                    continue
                try:
                    decoded, paths = self._process_batch_with_retry(
                        batch=batch,
                        prefix_func=prefix_func,
                        max_new_tokens=max_new_tokens,
                        batch_size=batch_size,
                    )
                    for img_path, decoded_text in zip(paths, decoded):
                        try:
                            parsed = json.loads(decoded_text)
                            df.loc[df[path_column] == img_path, col] = json.dumps(parsed)
                        except Exception as e:
                            df.loc[df[path_column] == img_path, col] = json.dumps(
                                {"error": str(e), "raw": decoded_text}
                            )
                    del batch, decoded
                    clear_memory()
                    if output_csv:
                        tmp = output_csv + ".tmp"
                        df.to_csv(tmp, index=False)
                        os.replace(tmp, output_csv)
                except Exception as e:
                    print(f"Error processing batch {batch_idx + 1}: {e}")
                    continue

        return df

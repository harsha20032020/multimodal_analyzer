"""Text analyzer — mirrors `modified_updated_code/vllm_config.py` + `test_vllm.py`.

Uses vLLM with lm-format-enforcer's vLLM logits processor for JSON-schema
constrained generation.
"""

import json
import os
from typing import Iterable, List, Optional, Sequence

import pandas as pd
from lmformatenforcer.integrations.vllm import (
    build_vllm_logits_processor,
    build_vllm_token_enforcer_tokenizer_data,
)
from tqdm import tqdm
from vllm import LLM, SamplingParams

from .experiment import Experiment


class TextAnalyzer:
    """Run experiments over a list of text strings via vLLM."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        dtype: str = "bfloat16",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = True,
        max_model_len: Optional[int] = None,
    ):
        self.model_name = model_name
        kwargs = dict(
            model=model_name,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
        )
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        print(f"[TextAnalyzer] Loading vLLM engine: {model_name}")
        self.llm = LLM(**kwargs)
        self.tokenizer_data = build_vllm_token_enforcer_tokenizer_data(self.llm)
        print("[TextAnalyzer] vLLM engine ready")

    def _infer(
        self,
        experiment: Experiment,
        texts: Sequence[str],
        max_new_tokens: int,
    ) -> List[dict]:
        parser = experiment.get_schema_parser()
        logits_processor = build_vllm_logits_processor(self.tokenizer_data, parser)
        sampling_params = SamplingParams(
            temperature=0.001,
            top_p=0.9,
            top_k=50,
            max_tokens=max_new_tokens,
            logits_processors=[logits_processor],
        )
        prompts = [f"{experiment.prompt}\n\nText: {t}" for t in texts]
        outputs = self.llm.generate(prompts, sampling_params)
        results = []
        for output in outputs:
            raw = output.outputs[0].text
            try:
                results.append({"output": json.loads(raw), "raw": raw})
            except json.JSONDecodeError as e:
                results.append({"output": None, "raw": raw, "error": str(e)})
        return results

    def run(
        self,
        texts: Sequence[str],
        experiments: Iterable[Experiment],
        batch_size: int = 100,
        max_new_tokens: int = 256,
        output_csv: Optional[str] = None,
        text_column: str = "text",
    ) -> pd.DataFrame:
        experiments = list(experiments)
        texts = list(texts)

        if output_csv and os.path.exists(output_csv):
            print(f"[TextAnalyzer] Resuming from {output_csv}")
            df = pd.read_csv(output_csv)
            if text_column not in df.columns:
                raise ValueError(f"Resume file missing column {text_column!r}")
        else:
            df = pd.DataFrame({text_column: texts})

        for exp in experiments:
            col = exp.output_column
            if col not in df.columns:
                df[col] = pd.NA

            to_run_idx = df.index[df[col].isna()].tolist()
            if not to_run_idx:
                print(f"[TextAnalyzer] {exp.name}: nothing to do")
                continue
            print(f"[TextAnalyzer] {exp.name}: {len(to_run_idx)} texts in batches of {batch_size}")

            for start in tqdm(range(0, len(to_run_idx), batch_size), desc=exp.name):
                idxs = to_run_idx[start : start + batch_size]
                batch_texts = df.loc[idxs, text_column].astype(str).tolist()
                results = self._infer(exp, batch_texts, max_new_tokens=max_new_tokens)
                for i, r in zip(idxs, results):
                    if r.get("output") is not None:
                        df.at[i, col] = json.dumps(r["output"])
                    else:
                        df.at[i, col] = json.dumps(r)
                if output_csv:
                    tmp = output_csv + ".tmp"
                    df.to_csv(tmp, index=False)
                    os.replace(tmp, output_csv)

        return df

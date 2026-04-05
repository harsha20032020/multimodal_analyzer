"""Shared helpers for the analyzers."""

import gc
import json
from typing import Any, Dict, Optional

import torch


def clear_memory() -> None:
    """Free CUDA and Python garbage so consecutive experiments don't accumulate state."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def parse_json_output(raw_text: str) -> Dict[str, Any]:
    """Parse a generated string into a dict.

    Returns the parsed object on success. On failure, returns a dict with
    ``error`` and ``raw`` keys so the caller can still write something
    informative into the results.
    """
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        return {"error": str(e), "raw": raw_text}

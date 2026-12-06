# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default tokenizer of a local Qwen4-35B-A3B checkpoint (``qwen4_moe``).

Qwen/Qwen4-35B-A3B (2026-12-03) is the Qwen4Exp architecture under the
``qwen4_moe`` model types; this tree builds its config with
``vllm/transformers_utils/configs/qwen4_moe.py`` and serves it with the Qwen4Exp
classes. Its own tokenizer (``Qwen4Tokenizer``, tiktoken) is remote code written
for transformers 5.26, which the pinned transformers (< 5.23) cannot run. The
checkpoint also ships an HF tokenizer and chat template for other engines in
``tokenizer-compat/``: that is the tokenizer a local checkpoint gets when none is
named (:func:`compat_tokenizer`), so ``--tokenizer`` is not needed. Quantized
checkpoints made from it (HI2, GGUF folders served with its config) ship the same
folder.

When the pinned transformers knows ``qwen4_moe`` itself, nothing changes.
This module imports nothing from vLLM or torch, so its rules are testable alone.
"""

from __future__ import annotations

import json
import os
from typing import Any

MODEL_TYPE = "qwen4_moe"
COMPAT_TOKENIZER_DIR = "tokenizer-compat"


def transformers_knows(model_type: str = MODEL_TYPE) -> bool:
    """True when the installed transformers has a config class for model_type."""
    try:
        from transformers import CONFIG_MAPPING
    except ImportError:
        return False
    return model_type in CONFIG_MAPPING


def needs_compat_tokenizer(config_dict: dict[str, Any]) -> bool:
    """A qwen4_moe config whose own tokenizer the installed transformers cannot run."""
    return config_dict.get("model_type") == MODEL_TYPE and not transformers_knows()


def compat_tokenizer(model: str | os.PathLike) -> str | None:
    """The tokenizer for a local qwen4_moe checkpoint: its ``tokenizer-compat/``
    folder, when it holds an HF tokenizer; else None (the model path stays the
    tokenizer, as for every other model)."""
    path = os.fspath(model)
    compat = os.path.join(path, COMPAT_TOKENIZER_DIR)
    if not os.path.isfile(os.path.join(compat, "tokenizer.json")):
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config_dict = json.load(f)
    except (OSError, ValueError):
        return None
    return compat if needs_compat_tokenizer(config_dict) else None

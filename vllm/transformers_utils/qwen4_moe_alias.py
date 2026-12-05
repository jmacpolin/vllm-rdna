# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B (``model_type: qwen4_moe``) read as Qwen4Exp (``qwen4_exp``).

Qwen/Qwen4-35B-A3B (2026-12-03) is the Qwen4 architecture Qwen3.8-Flash-Next
introduced, at other sizes, published under a new name: its config has exactly
Flash-Next's fields (hidden 2048 against 2560, 40 layers against 48, 256 experts
with 8 active against 512 with 10, hyper-connection rank 256 against 320), its
checkpoint exactly Flash-Next's tensor names, and its MTP block and rope the same.
The transformers this tree pins (< 5.23) has no ``qwen4_moe`` (5.26 adds it), so
the config would not load. Renamed to Qwen4Exp's names (the config's model types
and architectures), it is built by transformers' own ``Qwen4ExpConfig`` and served
by the Qwen4Exp model classes, so every path keyed on those names (the PLE n-gram
offload, the hybrid cache, MTP, the RDNA kernels) treats it as Flash-Next's
architecture. Only the names change: the sizes stay the checkpoint's.

Its tokenizer: the checkpoint's own (``Qwen4Tokenizer``, tiktoken) is remote code
written for transformers 5.26. It also ships an HF tokenizer and chat template for
other engines in ``tokenizer-compat/``; that is the tokenizer a local checkpoint
gets when none is named (:func:`compat_tokenizer`).

When the pinned transformers knows ``qwen4_moe`` itself, nothing is renamed.
This module imports nothing from vLLM or torch, so its rules are testable alone.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any

MODEL_TYPE = "qwen4_moe"
AS_MODEL_TYPE = "qwen4_exp"
# the names in a qwen4_moe config and their Qwen4Exp equivalents
SUB_MODEL_TYPES = {
    "text_config": ("qwen4_moe_text", "qwen4_exp_text"),
    "vision_config": ("qwen4_moe_vision", "qwen4_exp_vision"),
}
ARCHITECTURES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}


def transformers_knows(model_type: str = MODEL_TYPE) -> bool:
    """True when the installed transformers has a config class for model_type."""
    try:
        from transformers import CONFIG_MAPPING
    except ImportError:
        return False
    return model_type in CONFIG_MAPPING


def needs_alias(config_dict: dict[str, Any]) -> bool:
    """A qwen4_moe config that the installed transformers cannot build."""
    return config_dict.get("model_type") == MODEL_TYPE and not transformers_knows()


def as_qwen4_exp(config_dict: dict[str, Any]) -> dict[str, Any]:
    """A copy of a qwen4_moe config under Qwen4Exp's names; the sizes are kept."""
    out = copy.deepcopy(config_dict)
    out["model_type"] = AS_MODEL_TYPE
    out["architectures"] = [
        ARCHITECTURES.get(a, a) for a in out.get("architectures") or []
    ] or ["Qwen4ExpForConditionalGeneration"]
    for key, (old, new) in SUB_MODEL_TYPES.items():
        sub = out.get(key)
        if isinstance(sub, dict) and sub.get("model_type") in (old, None):
            sub["model_type"] = new
    return out


COMPAT_TOKENIZER_DIR = "tokenizer-compat"


def compat_tokenizer(model: str | os.PathLike) -> str | None:
    """The tokenizer for a local qwen4_moe checkpoint that is read as Qwen4Exp:
    its ``tokenizer-compat/`` folder, when it holds an HF tokenizer; else None
    (the model path stays the tokenizer, as for every other model)."""
    path = os.fspath(model)
    compat = os.path.join(path, COMPAT_TOKENIZER_DIR)
    if not os.path.isfile(os.path.join(compat, "tokenizer.json")):
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config_dict = json.load(f)
    except (OSError, ValueError):
        return None
    return compat if needs_alias(config_dict) else None

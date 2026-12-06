# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The default tokenizer of a local Qwen4-35B-A3B checkpoint (model_type qwen4_moe):
its tokenizer-compat/ folder (vllm/transformers_utils/qwen4_moe_tokenizer.py).

The module is loaded from its file, so these run without torch. The config is
built by upstream's Qwen4Moe* configs (tests/models/qwen4_exp/test_config.py).
"""

import importlib.util
import json
from pathlib import Path

_PATH = (
    Path(__file__).resolve().parents[2]
    / "vllm"
    / "transformers_utils"
    / "qwen4_moe_tokenizer.py"
)
_spec = importlib.util.spec_from_file_location("qwen4_moe_tokenizer", _PATH)
tok = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tok)

# The names of Qwen/Qwen4-35B-A3B's config.json (revision
# c06f0c19d9411aba77f8d5948f69ae825c7161cb); BlivionIaG/Qwen4-35B-A3B-HI2-4bpw has
# the same ones and the same tokenizer-compat/ folder.
QWEN4_35B_A3B = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048},
    "vision_config": {"model_type": "qwen4_moe_vision"},
}


def _checkpoint(root: Path, config: dict, compat: bool = True) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    if compat:
        (root / "tokenizer-compat").mkdir()
        (root / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    return root


def test_its_tokenizer_is_the_one_it_ships_for_other_engines(tmp_path, monkeypatch):
    monkeypatch.setattr(
        tok, "transformers_knows", lambda model_type=tok.MODEL_TYPE: False
    )
    q4 = _checkpoint(tmp_path / "Qwen4-35B-A3B", QWEN4_35B_A3B)
    assert tok.compat_tokenizer(q4) == str(q4 / "tokenizer-compat")
    assert tok.compat_tokenizer(str(q4)) == str(q4 / "tokenizer-compat")
    # without the folder, another model, a hub id: the model path stays the tokenizer
    assert (
        tok.compat_tokenizer(
            _checkpoint(tmp_path / "bare", QWEN4_35B_A3B, compat=False)
        )
        is None
    )
    flash_next = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert (
        tok.compat_tokenizer(_checkpoint(tmp_path / "flash-next", flash_next)) is None
    )
    assert tok.compat_tokenizer("Qwen/Qwen4-35B-A3B") is None
    # a transformers that knows qwen4_moe reads its own tokenizer itself
    monkeypatch.setattr(
        tok, "transformers_knows", lambda model_type=tok.MODEL_TYPE: True
    )
    assert tok.compat_tokenizer(q4) is None

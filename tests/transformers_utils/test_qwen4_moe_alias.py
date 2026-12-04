# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B's config (model_type qwen4_moe) read as Qwen4Exp
(vllm/transformers_utils/qwen4_moe_alias.py).

The module is loaded from its file, so the renaming rules run without torch; the
build through transformers' Qwen4ExpConfig runs where transformers is installed.
The config is Qwen/Qwen4-35B-A3B's config.json at revision
c06f0c19d9411aba77f8d5948f69ae825c7161cb (2026-12-03).
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2]
    / "vllm"
    / "transformers_utils"
    / "qwen4_moe_alias.py"
)
_spec = importlib.util.spec_from_file_location("qwen4_moe_alias", _PATH)
alias = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(alias)

QWEN4_35B_A3B = json.loads(r"""{
 "architectures": [
  "Qwen4MoeForConditionalGeneration"
 ],
 "image_token_id": 248056,
 "language_model_only": false,
 "model_type": "qwen4_moe",
 "text_config": {
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 248044,
  "dtype": "bfloat16",
  "eos_token_id": 248044,
  "full_attention_interval": 4,
  "hc_count": 4,
  "hc_lowrank": 256,
  "head_dim": 256,
  "heads_per_ngram": 8,
  "hidden_act": "silu",
  "hidden_size": 2048,
  "indexer_budget": 2048,
  "indexer_compress_ratio": 4,
  "indexer_head_dim": 128,
  "indexer_kv_heads": 1,
  "indexer_n_heads": 4,
  "initializer_range": 0.02,
  "layer_types": [
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention",
   "linear_attention",
   "linear_attention",
   "linear_attention",
   "full_attention"
  ],
  "linear_conv_kernel_dim": 4,
  "linear_key_head_dim": 128,
  "linear_num_key_heads": 16,
  "linear_num_value_heads": 32,
  "linear_value_head_dim": 128,
  "make_ngram_vocab_size_divisible_by": 512,
  "mamba_ssm_dtype": "float32",
  "max_position_embeddings": 1048576,
  "model_type": "qwen4_moe_text",
  "moe_intermediate_size": 512,
  "mtp": {
   "hybrid": true,
   "layer_types": [
    "full_attention"
   ],
   "mtp_use_hidden_state_from_layer": null,
   "num_hidden_layers": 1,
   "rope_theta": 10000000
  },
  "mtp_num_hidden_layers": 1,
  "mtp_use_dedicated_embeddings": false,
  "ngram_size": 3,
  "ngram_vocab_size_base": 10000000,
  "num_attention_heads": 16,
  "num_experts": 256,
  "num_experts_per_tok": 8,
  "num_hidden_layers": 40,
  "num_key_value_heads": 2,
  "output_gate_type": "sigmoid",
  "output_router_logits": false,
  "pad_token_id": null,
  "partial_rotary_factor": 0.25,
  "ple_conv_kernel_size": 4,
  "ple_embed_dim": 2048,
  "ple_layer_ids": [
   2
  ],
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
   "mrope_interleaved": true,
   "mrope_section": [
    11,
    11,
    10
   ],
   "partial_rotary_factor": 0.25,
   "rope_theta": 10000000,
   "rope_type": "default"
  },
  "router_aux_loss_coef": 0.001,
  "shared_expert_intermediate_size": 512,
  "split_ngram_parts": 128,
  "tie_word_embeddings": false,
  "use_cache": true,
  "vocab_size": 248320
 },
 "tie_word_embeddings": false,
 "transformers_version": "5.26.0.dev0",
 "video_token_id": 248057,
 "vision_config": {
  "deepstack_visual_indexes": [],
  "depth": 27,
  "hidden_act": "gelu_pytorch_tanh",
  "hidden_size": 1152,
  "in_channels": 3,
  "initializer_range": 0.02,
  "intermediate_size": 4304,
  "model_type": "qwen4_moe_vision",
  "num_heads": 16,
  "num_position_embeddings": 2304,
  "out_hidden_size": 2048,
  "patch_size": 16,
  "spatial_merge_size": 2,
  "temporal_patch_size": 2
 },
 "vision_end_token_id": 248054,
 "vision_start_token_id": 248053
}""")


def test_names_change_and_sizes_stay():
    src = copy.deepcopy(QWEN4_35B_A3B)
    out = alias.as_qwen4_exp(src)
    assert src == QWEN4_35B_A3B  # the input is not changed
    assert out["model_type"] == "qwen4_exp"
    assert out["architectures"] == ["Qwen4ExpForConditionalGeneration"]
    assert out["text_config"]["model_type"] == "qwen4_exp_text"
    assert out["vision_config"]["model_type"] == "qwen4_exp_vision"
    for key in ("text_config", "vision_config"):
        a, b = dict(out[key]), dict(QWEN4_35B_A3B[key])
        a.pop("model_type")
        b.pop("model_type")
        assert a == b  # every size and switch is the checkpoint's
    rest = {
        k: v
        for k, v in out.items()
        if k not in ("model_type", "architectures", "text_config", "vision_config")
    }
    assert rest == {k: v for k, v in QWEN4_35B_A3B.items() if k in rest}


def test_other_configs_are_left_alone():
    flash_next = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert not alias.needs_alias(flash_next)
    assert alias.as_qwen4_exp(
        {"model_type": "qwen4_moe", "architectures": ["SomethingElse"]}
    )["architectures"] == ["SomethingElse"]
    assert alias.as_qwen4_exp({"model_type": "qwen4_moe"})["architectures"] == [
        "Qwen4ExpForConditionalGeneration"
    ]


def test_built_by_transformers_qwen4exp_config():
    transformers = pytest.importorskip("transformers")
    from transformers import CONFIG_MAPPING

    if "qwen4_exp" not in CONFIG_MAPPING:
        pytest.skip(f"transformers {transformers.__version__} has no qwen4_exp")
    if "qwen4_moe" in CONFIG_MAPPING:
        assert not alias.needs_alias(
            QWEN4_35B_A3B
        )  # it knows the name itself: nothing is renamed
        return
    assert alias.needs_alias(QWEN4_35B_A3B)
    c = CONFIG_MAPPING["qwen4_exp"].from_dict(alias.as_qwen4_exp(QWEN4_35B_A3B))
    t = c.text_config
    assert (
        type(c).__name__ == "Qwen4ExpConfig"
        and type(t).__name__ == "Qwen4ExpTextConfig"
    )
    assert (
        t.hidden_size,
        t.num_hidden_layers,
        t.num_experts,
        t.num_experts_per_tok,
    ) == (2048, 40, 256, 8)
    assert (
        t.moe_intermediate_size,
        t.shared_expert_intermediate_size,
        t.hc_lowrank,
    ) == (512, 512, 256)
    assert (t.num_attention_heads, t.linear_num_value_heads, t.ple_layer_ids) == (
        16,
        32,
        [2],
    )
    assert t.max_position_embeddings == 1048576 and t.mtp_num_hidden_layers == 1
    assert c.vision_config.out_hidden_size == 2048


def _checkpoint(root: Path, config: dict, compat: bool = True) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    if compat:
        (root / "tokenizer-compat").mkdir()
        (root / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    return root


def test_its_tokenizer_is_the_one_it_ships_for_other_engines(tmp_path, monkeypatch):
    monkeypatch.setattr(
        alias, "transformers_knows", lambda model_type=alias.MODEL_TYPE: False
    )
    q4 = _checkpoint(tmp_path / "Qwen4-35B-A3B", QWEN4_35B_A3B)
    assert alias.compat_tokenizer(q4) == str(q4 / "tokenizer-compat")
    assert alias.compat_tokenizer(str(q4)) == str(q4 / "tokenizer-compat")
    # without the folder, another model, a hub id: the model path stays the tokenizer
    assert (
        alias.compat_tokenizer(
            _checkpoint(tmp_path / "bare", QWEN4_35B_A3B, compat=False)
        )
        is None
    )
    flash_next = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
    }
    assert (
        alias.compat_tokenizer(_checkpoint(tmp_path / "flash-next", flash_next)) is None
    )
    assert alias.compat_tokenizer("Qwen/Qwen4-35B-A3B") is None
    # a transformers that knows qwen4_moe reads its own tokenizer itself
    monkeypatch.setattr(
        alias, "transformers_knows", lambda model_type=alias.MODEL_TYPE: True
    )
    assert alias.compat_tokenizer(q4) is None

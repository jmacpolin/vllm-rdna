# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF_LOAD_FORMAT: the launcher passes a GGUF recipe's loader and shard folder itself.

They used to be the recipe's EXTRA_ARGS, which a caller's EXTRA_ARGS (an API key)
replaces: the server then read MODEL's safetensors, or none. ``serve_rdna.sh PRINT=1``
needs only a VENV directory; the stub python cannot import torch.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / "tools/rdna/serve_rdna.sh"
DROPPED = (
    "HIP_VISIBLE_DEVICES",
    "GPUIDS",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "PCI_BUSES",
    "VENV",
    "MODEL",
    "VIRTUAL_ENV",
    "GGUF_DIR",
    "EXTRA_ARGS",
)
RECIPES = ("flashnext-gguf-mtp0", "qwen4-35b-gguf-q8-tp4")


@pytest.fixture()
def venv(tmp_path):
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    return tmp_path / "venv"


def plan(venv, *args, **env):
    full = {k: v for k, v in os.environ.items() if k not in DROPPED}
    full.update(VENV=str(venv), MODEL="/nonexistent/model", PRINT="1", **env)
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        capture_output=True,
        text=True,
        env=full,
        cwd=REPO,
        timeout=60,
    )


@pytest.mark.parametrize("recipe", RECIPES)
def test_loader_flags_survive_a_callers_extra_args(venv, recipe):
    result = plan(
        venv, f"RECIPE={recipe}", "GGUF_DIR=/m/gguf dir", "EXTRA_ARGS=--api-key k"
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "'--load-format' 'qwen4exp_gguf'" in out
    assert """'--model-loader-extra-config' '{"gguf_dir":"/m/gguf dir"}'""" in out
    assert out.index("'--model-loader-extra-config'") < out.index("'--api-key' 'k'")


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_gguf_recipe_without_gguf_dir_is_refused(venv, recipe):
    result = plan(venv, f"RECIPE={recipe}")
    assert result.returncode != 0
    assert "GGUF_DIR is not set" in result.stderr


def test_a_gguf_dir_that_would_break_the_json_is_refused(venv):
    result = plan(venv, "RECIPE=qwen4-35b-gguf-q8-tp4", 'GGUF_DIR=/m/a"b')
    assert result.returncode != 0
    assert "double quote or a backslash" in result.stderr


def test_a_recipe_without_the_key_passes_no_loader(venv):
    result = plan(venv, "RECIPE=qwen4-35b-tp4", "GGUF_DIR=/m/gguf")
    assert result.returncode == 0, result.stderr
    assert "'--load-format'" not in result.stdout

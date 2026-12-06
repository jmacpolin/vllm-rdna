# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream's ``qwen3_8_flash_next`` name for the model this fork calls ``qwen4_exp``.

Upstream vLLM renamed this model family to ``qwen3_8_flash_next``; this fork merged
it earlier under its own working name and never took the rename. Code written
against upstream asks for this module by that name - the weightless steering
plugin's ``qwen38fn`` adapter is the one here, its shadowed arch names and its
copied ``forward`` both upstream's - and without it the import fails, the adapter
does not load, and the Qwen4Exp* / Qwen3_8FlashNext* archs cannot be steered at
all (v620-Experimentation 04-VLLM.md, "GLP steering vectors").

The name maps are in ``nvidia.model``, the module upstream's own import names.
Nothing else is added: no file this fork already has is touched, no registry entry
is created (a checkpoint still resolves through the Qwen4Exp* names the fork
registers), and nothing imports this package unless a caller asks for the upstream
name, so an unsteered server is the same server as before.
"""

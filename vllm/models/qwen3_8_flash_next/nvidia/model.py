# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The module path upstream's ``qwen3_8_flash_next`` imports resolve to, name-mapped
onto this fork's ``qwen4_exp`` implementation.

The vendor directory is spelled ``nvidia`` because that is the path upstream's own
import line names::

    from vllm.models.qwen3_8_flash_next.nvidia.model import (
        Qwen3_8FlashNextModel,
        Qwen3_8FlashNextForCausalLM,
        Qwen3_8FlashNextForConditionalGeneration,
    )

The *implementation* is not chosen by that spelling: it follows the same platform
switch as ``vllm.models.qwen4_exp.__getattr__``, so on ROCm - the only accelerator
this fork's RDNA2 port runs on - the classes below are the fork's
``vllm.models.qwen4_exp.amd.model`` ones, and on CUDA its ``nvidia`` ones.

One hazard this alias hands to a caller, recorded because it is not visible from
here: an adapter written against upstream does not only import these classes, it
may also carry a verbatim copy of upstream's ``forward`` and define it on a
subclass, where it wins over the implementation's own. This fork's
``Qwen4ExpModel.forward`` is a different, longer function - HC sequence parallel,
PLE prefetch, DFlash aux hidden states, the ``qwen4_exp_store_mtp_hidden`` op - so
such a copy silently replaces this fork's forward instead of extending it. The
weightless adapter's copy is ported to this fork's shape by the rig's image build
(v620-Experimentation `containers/vllm/weightless-qwen38fn-fork.patch`), which
fails if the copy and the forward resolved here drift apart
(`containers/vllm/weightless-qwen38fn.py`).

Not mapped: the MTP drafter and the ``common/`` hyper-connection helpers. Nothing
in this tree asks for them by upstream's name, and a name no caller has is a name
nobody can check.
"""

from vllm.platforms import current_platform

if current_platform.is_xpu() or current_platform.is_tpu():
    raise NotImplementedError("Qwen4Exp currently supports CUDA and ROCm only")

if current_platform.is_rocm():
    from vllm.models.qwen4_exp.amd import model as _impl
else:
    from vllm.models.qwen4_exp.nvidia import model as _impl

# Upstream's spellings of the classes this fork names Qwen4Exp*.
Qwen3_8FlashNextModel = _impl.Qwen4ExpModel
Qwen3_8FlashNextForCausalLM = _impl.Qwen4ExpForCausalLM
Qwen3_8FlashNextForConditionalGeneration = (
    _impl.Qwen4ExpForConditionalGeneration
)

# ... and every other name the upstream module owns, because code copied out of
# it resolves its helpers bare at module scope (`sp_shard`, `sp_all_gather`,
# `logger`, `os`, the tensor types and group getters). The implementation
# module's own namespace is the only list of those that stays true across a
# release; a hand-written one goes stale the first time the fork's forward calls
# one more helper. Same objects, no wrappers, so a subclass sees exactly what the
# fork's class sees.
globals().update(
    {
        k: v
        for k, v in vars(_impl).items()
        if not k.startswith("_") and k not in globals()
    }
)

__all__ = [
    "Qwen3_8FlashNextForCausalLM",
    "Qwen3_8FlashNextForConditionalGeneration",
    "Qwen3_8FlashNextModel",
]

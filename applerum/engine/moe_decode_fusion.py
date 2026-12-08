"""Prototype: fused Metal kernels for one-token MoE decode (Qwen3.5/3.6 MoE).

Adapter between mlx-lm's ``Qwen3NextSparseMoeBlock`` (with applerum's
``FusedSwitchGLU`` as ``switch_mlp``) and the routed-expert decode kernels
vendored from oMLX (``omlx_kernels/``, Apache-2.0). After the router gemv, a
block runs as two launches (gate+up with SwiGLU and the folded softmax/top-k,
then down with the combine) instead of about ten.

Only batch-1 single-token inputs take it. Prefill, batches and every layout
the kernels do not reproduce keep mlx-lm's body.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

from applerum.engine.omlx_kernels import moe_routed_decode as _rd
from applerum.engine.omlx_kernels.module_cache import cached_per_module
from applerum.engine.omlx_kernels.moe_router import router_eligible, softmax_topk_row

logger = logging.getLogger(__name__)

_FLAG = "_applerum_routed_decode_on"
_PLAN_SLOT = "_omlx_routed_decode_plan"
# Kernel instantiations that have run once. A kernel is a separate Metal
# library per weight format, activation dtype and shape, built on its first
# dispatch.
_proven: set = set()


def _instantiation(plan, folded: bool, logits) -> tuple:
    """What selects the Metal libraries one call of *plan* runs."""
    first = plan.topk_kernel if folded else plan.gate_up_kernel
    return (
        id(first),
        id(plan.down_kernel),
        plan.dtype,
        plan.hidden,
        plan.top_k,
        plan.gate_up_output,
        logits.shape[-1],
    )


def _patched_call_factory(orig_call):
    def patched_call(self, x):
        if (
            _FLAG not in self.__dict__
            or self.sharding_group is not None
            or not self.norm_topk_prob
        ):
            return orig_call(self, x)
        plan = _rd.routed_decode_plan(self, x)
        if plan is None or not plan.fold or not router_eligible(x, self.num_experts):
            return orig_call(self, x)
        if plan.router_logits is not None:
            logits = plan.router_logits(x)
        else:
            logits = self["gate"](x)
        folded = _rd._topk_folds(plan, logits)
        inds = scores = None
        if not folded:
            routing = softmax_topk_row(logits, self.top_k)
            if routing is None:
                return orig_call(self, x)
            inds, scores = routing
        try:
            if folded:
                y = _rd.routed_decode_logits(plan, x, logits)
            else:
                y = _rd.routed_decode(plan, x, inds, scores)
            key = _instantiation(plan, folded, logits)
            if key not in _proven:
                # Surface a kernel build failure while the call can still
                # fall back, once per instantiation.
                mx.eval(y)
                _proven.add(key)
        except Exception:
            _rd._DISABLED = True
            logger.warning(
                "fused routed-expert decode failed; composed fallback",
                exc_info=True,
            )
            return orig_call(self, x)
        return y

    patched_call._applerum_original = orig_call
    return patched_call


def _down_is_fast(block) -> bool:
    """Whether the experts' down projection takes MLX's ``qmv_fast``.

    Upstream also plans the slower ``qmv`` traversal. At intermediate size 64
    (4-bit) that path came out one ulp off the composed block in one of 3072
    outputs, so only the layout measured bit-identical is taken (512 on
    Qwen3.5/3.6-35B-A3B).
    """
    down = block["switch_mlp"]["down_proj"]
    inter = down["weight"].shape[-1] * 32 // down.bits
    fmt = _rd._mlx_format(down, inter, down["weight"].shape[1])
    return fmt is not None and fmt.fast


def install_routed_decode(model: Any) -> int:
    """Wrap ``Qwen3NextSparseMoeBlock.__call__`` (once per process) and build
    every block's plan on the calling (load) thread. Returns the number of
    blocks that take the fused path."""
    if not mx.metal.is_available():
        return 0
    from mlx_lm.models import qwen3_next as q3n

    cls = q3n.Qwen3NextSparseMoeBlock
    if not getattr(cls, "_applerum_routed_decode", False):
        cls.__call__ = _patched_call_factory(cls.__call__)
        cls._applerum_routed_decode = True

    count = 0
    for _, module in model.named_modules():
        if type(module) is cls:
            plan = cached_per_module(module, _PLAN_SLOT, _rd._build_plan, depth=2)
            if plan is not None and plan.fold and _down_is_fast(module):
                module.__dict__[_FLAG] = True
                count += 1
    return count


def uninstall_routed_decode(model: Any) -> None:
    for _, module in model.named_modules():
        module.__dict__.pop(_FLAG, None)

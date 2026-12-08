"""Prototype: fused GDN prework for one-token decode (Qwen3.5/3.6 hybrids).

mlx-lm's ``qwen3_5.GatedDeltaNet`` runs, per layer and token, a concat with
the conv state, a depthwise conv1d, SiLU, the q/k/v split, two RMS norms with
their scales and the next conv-state slice as about ten small launches. The
kernel vendored from oMLX (``omlx_kernels/gdn_prework.py``) does them in one.
Projections, the recurrence, the gated norm and ``out_proj`` are unchanged.

Only batch-1 single-token inputs with a warm ``ArraysCache`` take it.
"""

from __future__ import annotations

import logging
from typing import Any

import mlx.core as mx

from applerum.engine.omlx_kernels.gdn_prework import gdn_prework_fused

logger = logging.getLogger(__name__)

_FLAG = "_applerum_gdn_prework_on"
_DTYPES = (mx.bfloat16, mx.float16)
_state = {"disabled": False}
# Activation dtypes whose kernel instantiation has run once. The kernel is
# templated on the dtype, so each one is a separate Metal library that is
# built on its first dispatch.
_proven: set = set()


def _eligible(module, inputs, mask, cache) -> bool:
    from mlx_lm.models.cache import ArraysCache

    if (
        _state["disabled"]
        or module.training
        or module.sharding_group is not None
        or mask is not None
        or type(cache) is not ArraysCache
        or cache.lengths is not None
        or cache.left_padding is not None
        or inputs.shape != (1, 1, module.hidden_size)
        or inputs.dtype not in _DTYPES
    ):
        return False
    conv_state, state = cache[0], cache[1]
    return (
        isinstance(conv_state, mx.array)
        and conv_state.shape == (1, 3, module.conv_dim)
        and conv_state.dtype == inputs.dtype
        and isinstance(state, mx.array)
        and state.dtype == mx.float32
    )


def _static_ok(module) -> bool:
    conv = module.get("conv1d")
    return (
        conv is not None
        and module.head_k_dim == 128
        and module.head_v_dim == 128
        and module.conv_kernel_size == 4
        and conv.weight.shape == (module.conv_dim, 4, 1)
        and conv.weight.dtype in _DTYPES
        and "bias" not in conv
    )


def _patched_call_factory(orig_call, gated_delta_update, eps_on_sum: bool):
    scales = {
        dtype: (mx.array(128**-1, dtype=dtype), mx.array(128**-0.5, dtype=dtype))
        for dtype in _DTYPES
    }
    mx.eval(scales)

    def patched_call(self, inputs, mask=None, cache=None):
        if (
            _FLAG not in self.__dict__
            or type(self).__call__ is not patched_call
            or not _eligible(self, inputs, mask, cache)
        ):
            return orig_call(self, inputs, mask, cache)
        conv_w = self.conv1d.weight
        if conv_w.dtype != inputs.dtype:
            return orig_call(self, inputs, mask, cache)
        mixed_qkv = self.in_proj_qkv(inputs)
        if mixed_qkv.dtype != inputs.dtype:
            return orig_call(self, inputs, mask, cache)
        z = self.in_proj_z(inputs).reshape(1, 1, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)
        q_scale, k_scale = scales[inputs.dtype]
        try:
            q, k, v, conv_state = gdn_prework_fused(
                mixed_qkv,
                cache[0],
                conv_w,
                q_scale,
                k_scale,
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                eps_on_sum=eps_on_sum,
            )
            if inputs.dtype not in _proven:
                # Surface a kernel build failure before the cache is touched.
                mx.eval(q, k, v, conv_state)
                _proven.add(inputs.dtype)
        except Exception:
            _state["disabled"] = True
            logger.warning("fused GDN prework failed; stock fallback", exc_info=True)
            return orig_call(self, inputs, mask, cache)
        out, state = gated_delta_update(
            q, k, v, a, b, self.A_log, self.dt_bias, cache[1], None, use_kernel=True
        )
        cache[0], cache[1] = conv_state, state
        cache.advance(1)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(1, 1, -1))

    patched_call._applerum_original = orig_call
    return patched_call


def install_gdn_prework(model: Any) -> int:
    """Wrap ``qwen3_5.GatedDeltaNet.__call__`` (once per process) and flag
    every layer of *model* whose geometry the kernel reproduces."""
    if not mx.metal.is_available():
        return 0
    from mlx_lm.models import gated_delta
    from mlx_lm.models import qwen3_5 as q3n

    cls = q3n.GatedDeltaNet
    if not getattr(cls, "_applerum_gdn_prework", False):
        # mlx-lm main moved the l2norm eps onto sum(x^2) (normalize_qk).
        eps_on_sum = hasattr(gated_delta, "normalize_qk")
        cls.__call__ = _patched_call_factory(
            cls.__call__, gated_delta.gated_delta_update, eps_on_sum
        )
        cls._applerum_gdn_prework = True

    count = 0
    for _, module in model.named_modules():
        if type(module) is cls and _static_ok(module):
            module.__dict__[_FLAG] = True
            count += 1
    return count


def uninstall_gdn_prework(model: Any) -> None:
    for _, module in model.named_modules():
        module.__dict__.pop(_FLAG, None)

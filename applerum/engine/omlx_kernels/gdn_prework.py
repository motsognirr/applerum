# SPDX-License-Identifier: Apache-2.0
# Modified from oMLX v0.8.5 for applerum; the changes are listed in __init__.py.
#
# Kernel adapted from mlx-serve (src/transformer.zig, GDN_PREWORK_SOURCE),
# itself a port of the mlxfast-challenge qwen35_packed_gdn_prework kernel.
"""Fused GDN prework kernel for one-token decode (Qwen3.5/3.6).

Vendored from oMLX v0.8.5 ``omlx/patches/qwen35_gdn_prework.py``: only the
Qwen3.5 prework kernel and its launcher. ``EPS_EXPR`` is an applerum change:
upstream puts the q/k norm eps on sum(x^2) (mlx-lm main ``normalize_qk``),
the mlx-lm release applerum pins puts it on mean(x^2)
(``mx.fast.rms_norm(q, None, 1e-6)``).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

_KERNELS: dict = {}

# mx.sum reduces a row's lane partials with simd_sum, which MLX runs in FP32
# for BF16 (rounded once by the caller) and natively in half for FP16.
_L2_SUM_HEADER = """
    template <typename T>
    inline float omlx_l2_row_sum(T partial) {
        if constexpr (metal::is_same_v<T, half>) {
            return float(simd_sum(partial));
        } else {
            float tv = float(partial);
            tv += simd_shuffle_xor(tv, short(16));
            tv += simd_shuffle_xor(tv, short(8));
            tv += simd_shuffle_xor(tv, short(4));
            tv += simd_shuffle_xor(tv, short(2));
            tv += simd_shuffle_xor(tv, short(1));
            return tv;
        }
    }
"""

_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint batch_idx = threadgroup_position_in_grid.y / uint(S);
    uint row = threadgroup_position_in_grid.y % uint(S);
    uint logical_head = threadgroup_position_in_grid.z;
    constexpr uint q_heads = uint(HK);
    constexpr uint k_head_base = uint(HK);
    constexpr uint v_head_base = 2 * uint(HK);
    bool is_q = logical_head < q_heads;
    bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
    uint head = is_q ? logical_head
               : (is_k ? logical_head - k_head_base : logical_head - v_head_base);
    uint channel_base = is_q ? head * uint(DK)
                       : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
                               : 2 * uint(HK) * uint(DK) + head * uint(DV));
    T activated[4];
    float sumsq = 0.0f;
    T l2acc = T(0);
    for (uint i = 0; i < 4; ++i) {
        uint channel = channel_base + lane * 4 + i;
        float acc = 0.0f;
        for (uint tap = 0; tap < 4; ++tap) {
            uint input_row = row + tap;
            const T xv = input_row < uint(NKEEP)
                ? conv_state[(batch_idx * uint(NKEEP) + input_row) * uint(C) + channel]
                : qkv[(batch_idx * uint(S) + input_row - uint(NKEEP)) * uint(C) + channel];
            acc += float(xv) * float(conv_w[channel * 4 + tap]);
        }
        const T conv = T(acc);
        const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
        const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
        activated[i] = act;
        if (L2) {
            const T sqv = T(float(act) * float(act));
            l2acc = T(float(l2acc) + float(sqv));
        } else {
            float value = float(act);
            sumsq += value * value;
        }
    }
    if (is_q || is_k) {
        uint out_base = ((batch_idx * uint(S) + row) * uint(HK) + head) * uint(DK) + lane * 4;
        if (L2) {
            // Stock Qwen4 L2 chain: x * rsqrt(sum(square(x), -1) + 1e-6),
            // with dk^-0.5 applied to q only.  mx.square rounds per
            // element; mx.sum accumulates each lane's four contiguous
            // values sequentially in T, reduces the lanes as
            // omlx_l2_row_sum does and rounds once.  Mirror every rounding
            // site exactly.
            float tv = omlx_l2_row_sum(l2acc);
            const T eps = T(float(T(tv)) + float(T(1e-6f)));
            const T inv = T(metal::precise::rsqrt(float(eps)));
            for (uint i = 0; i < 4; ++i) {
                const T l2 = T(float(activated[i]) * float(inv));
                const T value = is_q ? T(float(l2) * float(q_scale)) : l2;
                if (is_q) {
                    q_out[out_base + i] = value;
                } else {
                    k_out[out_base + i] = value;
                }
            }
        } else {
            sumsq = simd_sum(sumsq);
            // normalize_qk: the l2norm eps 1e-6 lands on sum(x^2), so the
            // RMS form uses 1e-6 / DK.
            float inv = metal::precise::rsqrt(sumsq / float(DK) + __EPS__);
            const T scale = is_q ? q_scale : k_scale;
            for (uint i = 0; i < 4; ++i) {
                const T rms = T(1) * T(float(activated[i]) * inv);
                const T value = scale * rms;
                if (is_q) {
                    q_out[out_base + i] = value;
                } else {
                    k_out[out_base + i] = value;
                }
            }
        }
    } else {
        uint out_base = ((batch_idx * uint(S) + row) * uint(HV) + head) * uint(DV) + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            v_out[out_base + i] = activated[i];
        }
    }
    if (S < NKEEP && row == 0) {
        for (uint old_row = 0; old_row < uint(NKEEP - S); ++old_row) {
            uint dst = (batch_idx * uint(NKEEP) + old_row) * uint(C)
                       + channel_base + lane * 4;
            uint src = (batch_idx * uint(NKEEP) + old_row + uint(S)) * uint(C)
                       + channel_base + lane * 4;
            for (uint i = 0; i < 4; ++i) {
                conv_out[dst + i] = conv_state[src + i];
            }
        }
    }
    if (row + uint(NKEEP) >= uint(S)) {
        uint state_row = row + uint(NKEEP) - uint(S);
        uint raw_base = (batch_idx * uint(S) + row) * uint(C) + channel_base + lane * 4;
        uint state_base = (batch_idx * uint(NKEEP) + state_row) * uint(C) + channel_base + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            conv_out[state_base + i] = qkv[raw_base + i];
        }
    }
"""


def _kernel(eps_on_sum: bool) -> Any:
    kernel = _KERNELS.get(eps_on_sum)
    if kernel is None:
        eps = "1e-6f / float(DK)" if eps_on_sum else "1e-6f"
        kernel = _KERNELS[eps_on_sum] = mx.fast.metal_kernel(
            name=f"omlx_qwen35_gdn_prework_{'sum' if eps_on_sum else 'mean'}",
            input_names=["qkv", "conv_state", "conv_w", "q_scale", "k_scale"],
            output_names=["q_out", "k_out", "v_out", "conv_out"],
            header=_L2_SUM_HEADER,
            source=_SOURCE.replace("__EPS__", eps),
        )
    return kernel


def gdn_prework_fused(
    qkv,
    conv_state,
    conv_w,
    q_scale,
    k_scale,
    hk,
    hv,
    dk,
    dv,
    l2=False,
    eps_on_sum=True,
):
    """One fused dispatch. qkv [B,S,C], conv_state [B,3,C], conv_w [C,4,1].

    l2=True selects the Qwen4 L2 q/k normalization (q_scale carries the
    dk^-0.5 query scale); otherwise the Qwen3.5 RMS scaling is used.
    """
    batch_size = qkv.shape[0]
    s_len = qkv.shape[1]
    c_dim = qkv.shape[2]
    outs = _kernel(eps_on_sum)(
        inputs=[qkv, conv_state, conv_w, q_scale, k_scale],
        template=[
            ("T", qkv.dtype),
            ("HK", hk),
            ("HV", hv),
            ("DK", dk),
            ("DV", dv),
            ("NKEEP", 3),
            ("C", c_dim),
            ("S", s_len),
            ("L2", 1 if l2 else 0),
        ],
        grid=(32, batch_size * s_len, 2 * hk + hv),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch_size, s_len, hk, dk),
            (batch_size, s_len, hk, dk),
            (batch_size, s_len, hv, dv),
            (batch_size, 3, c_dim),
        ],
        output_dtypes=[qkv.dtype] * 4,
    )
    return outs

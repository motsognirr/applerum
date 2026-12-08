"""Metal kernels vendored from oMLX (https://github.com/jundot/omlx), Apache-2.0.

The license text is in the LICENSE file beside this module; the rest of
applerum is MIT. Each file keeps its SPDX header. Changes from upstream v0.8.5:
the verify-window kernels, the unused helpers (``stacked_weights``,
``fused_moe_combine``, ``router_logits_row``, ``softmax_topk_rows``) and the
mlx-vlm class patches are removed, class
lookups point at mlx-lm's Qwen3-Next modules, the GDN normalization epsilon is
selectable to match the installed mlx-lm, and the files are ruff-formatted.
"""

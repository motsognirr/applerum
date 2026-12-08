"""Fused one-token decode kernels (moe_decode_fusion.py, gdn_decode_fusion.py).

The kernels are vendored from oMLX. What these tests pin, on real mlx-lm
modules at the smallest shapes the kernels accept:

- GDN prework: bit-identical to mlx-lm's ``GatedDeltaNet`` (output and both
  cache states).
- Routed experts: bit-identical to the composed block *given the kernel's
  routing* (experts in descending score order, scores renormalized in fp32).
  Against mlx-lm's own routing the expert set is the same and the output is
  close, not equal: the bf16 sum over the experts runs in another order.
"""

import threading
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

# The fixture skips without Metal and makes the GPU the default device: CI
# runs the suite on the CPU device, where the composed reference would not
# be the Metal arithmetic the kernels reproduce.
pytestmark = pytest.mark.usefixtures("metal_default_device")

from mlx_lm.models import qwen3_5, qwen3_next  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402

from applerum.engine import gdn_decode_fusion, moe_decode_fusion  # noqa: E402
from applerum.engine.moe_fusion import fuse_switch_glu_layers  # noqa: E402
from applerum.engine.omlx_kernels import moe_routed_decode  # noqa: E402
from applerum.engine.omlx_kernels.moe_router import fused_router_topk  # noqa: E402

HIDDEN, INTER, EXPERTS, TOP_K = 512, 512, 256, 8


class _Model(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers


def _moe_block(**kwargs):
    return _moe_block_sized(inter=INTER, **kwargs)


def _moe_block_sized(*, inter, quantized_router=False, dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    args = SimpleNamespace(
        hidden_size=HIDDEN,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        norm_topk_prob=True,
        num_experts=EXPERTS,
        num_experts_per_tok=TOP_K,
    )
    block = qwen3_next.Qwen3NextSparseMoeBlock(args)
    block.set_dtype(dtype)
    router = block.gate
    nn.quantize(
        block,
        group_size=64,
        bits=4,
        class_predicate=lambda _, m: (
            hasattr(m, "to_quantized") and (quantized_router or m is not router)
        ),
    )
    block.eval()  # as mlx-lm's load does
    mx.eval(block.parameters())
    return block


def _installed_moe(**kwargs):
    block = _moe_block(**kwargs)
    model = _Model([block])
    assert fuse_switch_glu_layers(model) == 1
    assert moe_decode_fusion.install_routed_decode(model) == 1
    return block


def _token(dtype=mx.bfloat16, tokens=1, seed=1):
    mx.random.seed(seed)
    x = mx.random.normal((1, tokens, HIDDEN)).astype(dtype)
    mx.eval(x)
    return x


def _stock_moe(block, x):
    return type(block).__call__._applerum_original(block, x)


def _composed_with_kernel_routing(block, x):
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    inds, scores = fused_router_topk(gates, block.top_k)
    y = (block.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
    shared = mx.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
    return y + shared


class TestRoutedExpertDecode:
    @pytest.mark.parametrize("quantized_router", [False, True])
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    def test_bit_identical_given_the_kernel_routing(self, quantized_router, dtype):
        block = _installed_moe(quantized_router=quantized_router, dtype=dtype)
        moe_decode_fusion._proven.clear()
        for seed in range(16):
            x = _token(dtype, seed=seed)
            assert mx.array_equal(block(x), _composed_with_kernel_routing(block, x))
        # Proven per instantiation: this dtype's kernels, not just any.
        assert [key[2] for key in moe_decode_fusion._proven] == [dtype]
        assert not moe_routed_decode._DISABLED

    def test_same_experts_and_close_to_mlx_lm(self):
        block = _installed_moe()
        x = _token()
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        stock_inds = mx.argpartition(gates, kth=-TOP_K, axis=-1)[..., -TOP_K:]
        kernel_inds, _ = fused_router_topk(gates, TOP_K)
        assert set(stock_inds.reshape(-1).tolist()) == set(
            kernel_inds.reshape(-1).tolist()
        )
        got = block(x).astype(mx.float32)
        want = _stock_moe(block, x).astype(mx.float32)
        assert mx.abs(got - want).max().item() <= 0.05 * mx.abs(want).max().item()

    def test_slow_down_projection_layout_is_not_taken(self):
        # Intermediate size 64 sends the down projection through MLX's qmv
        # (not qmv_fast); that layout was one ulp off in testing.
        block = _moe_block_sized(inter=64)
        model = _Model([block])
        assert fuse_switch_glu_layers(model) == 1
        assert moe_decode_fusion.install_routed_decode(model) == 0
        x = _token()
        assert mx.array_equal(block(x), _stock_moe(block, x))

    def test_multi_token_input_keeps_the_mlx_lm_body(self):
        block = _installed_moe()
        x = _token(tokens=5)
        assert mx.array_equal(block(x), _stock_moe(block, x))

    def test_block_without_a_plan_is_untouched(self):
        installed = _installed_moe()
        assert moe_decode_fusion._FLAG in installed.__dict__
        other = _moe_block()  # never installed, still unfused
        x = _token()
        assert moe_decode_fusion._FLAG not in other.__dict__
        assert mx.array_equal(other(x), _stock_moe(other, x))

    def test_uninstall_restores_the_mlx_lm_body(self):
        block = _installed_moe()
        moe_decode_fusion.uninstall_routed_decode(_Model([block]))
        x = _token()
        assert mx.array_equal(block(x), _stock_moe(block, x))

    def test_runs_on_another_thread_than_the_one_that_installed(self):
        block = _installed_moe()
        x = _token()
        want = _composed_with_kernel_routing(block, x)
        mx.eval(want)
        result = {}

        def work():
            try:
                y = block(x)
                mx.eval(y)
                result["y"] = y
            except Exception as exc:  # pragma: no cover - failure path
                result["error"] = exc

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        assert "error" not in result, result.get("error")
        assert mx.array_equal(result["y"], want)


def _gdn(dtype=mx.bfloat16, seed=0):
    mx.random.seed(seed)
    config = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    layer = qwen3_5.GatedDeltaNet(config)
    layer.set_dtype(dtype)
    nn.quantize(layer, group_size=64, bits=4)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


def _stock_gdn(layer, x, cache):
    return type(layer).__call__._applerum_original(layer, x, None, cache)


def _warm_cache(layer, dtype=mx.bfloat16):
    cache = ArraysCache(size=2)
    mx.random.seed(7)
    prompt = mx.random.normal((1, 6, layer.hidden_size)).astype(dtype)
    mx.eval(_stock_gdn(layer, prompt, cache), cache[0], cache[1])
    return cache


def _copy(cache):
    clone = ArraysCache(size=2)
    clone[0], clone[1] = cache[0], cache[1]
    return clone


class TestGdnPrework:
    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    def test_bit_identical_to_mlx_lm(self, dtype):
        layer = _gdn(dtype)
        assert gdn_decode_fusion.install_gdn_prework(_Model([layer])) == 1
        gdn_decode_fusion._proven.clear()
        stock_cache = _warm_cache(layer, dtype)
        fused_cache = _copy(stock_cache)
        for seed in range(4):
            mx.random.seed(seed)
            x = mx.random.normal((1, 1, layer.hidden_size)).astype(dtype)
            want = _stock_gdn(layer, x, stock_cache)
            got = layer(x, None, fused_cache)
            mx.eval(want, got)
            assert mx.array_equal(got, want)
            assert mx.array_equal(fused_cache[0], stock_cache[0])
            assert mx.array_equal(fused_cache[1], stock_cache[1])
        # Proven per dtype: each one is its own kernel build.
        assert gdn_decode_fusion._proven == {dtype}
        assert gdn_decode_fusion._state == {"disabled": False}

    def test_cold_cache_and_multi_token_keep_the_mlx_lm_body(self):
        layer = _gdn()
        gdn_decode_fusion.install_gdn_prework(_Model([layer]))
        mx.random.seed(3)
        prompt = mx.random.normal((1, 5, layer.hidden_size)).astype(mx.bfloat16)
        a, b = ArraysCache(size=2), ArraysCache(size=2)
        assert mx.array_equal(layer(prompt, None, a), _stock_gdn(layer, prompt, b))
        assert mx.array_equal(a[1], b[1])

    def test_unsupported_head_size_is_not_flagged(self):
        layer = _gdn()
        layer.head_k_dim = 64
        assert gdn_decode_fusion.install_gdn_prework(_Model([layer])) == 0

    def test_a_later_class_patch_takes_over(self):
        # gdn_rollback replaces GatedDeltaNet.__call__ while a speculative
        # decoder is active; the fused path must then stand down.
        layer = _gdn()
        gdn_decode_fusion.install_gdn_prework(_Model([layer]))
        cls = type(layer)
        ours = cls.__call__
        calls = []

        def outer(self, inputs, mask=None, cache=None):
            calls.append(1)
            return ours(self, inputs, mask, cache)

        outer._applerum_original = ours._applerum_original
        cls.__call__ = outer
        before = set(gdn_decode_fusion._proven)
        try:
            stock_cache = _warm_cache(layer)
            fused_cache = _copy(stock_cache)
            x = mx.random.normal((1, 1, layer.hidden_size)).astype(mx.bfloat16)
            gdn_decode_fusion._proven.clear()
            got = layer(x, None, fused_cache)
            mx.eval(got)
            # Still unproven: the kernel did not run under the outer patch.
            assert not gdn_decode_fusion._proven
            assert calls
            assert mx.array_equal(got, _stock_gdn(layer, x, stock_cache))
        finally:
            cls.__call__ = ours
            gdn_decode_fusion._proven.update(before)


class TestSpeculativeRollbackCoexists:
    def test_upstream_source_check_sees_through_the_prework_wrapper(self):
        # gdn_rollback hashes GatedDeltaNet.__call__ before a speculative
        # decoder may patch it. The prework wrapper is not mlx-lm's source;
        # the check must judge the function the wrapper falls back to.
        from applerum.engine.gdn_rollback import validate_gdn_upstream_sources

        gdn_decode_fusion.install_gdn_prework(_Model([_gdn()]))
        assert hasattr(qwen3_5.GatedDeltaNet.__call__, "_applerum_original")
        validate_gdn_upstream_sources(qwen3_5.GatedDeltaNet)

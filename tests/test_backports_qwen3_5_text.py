"""`qwen3_5_text` checkpoints load through mlx-lm's `qwen3_5` module.

transformers saves a text-only Qwen3.5 (`Qwen3_5ForCausalLM`, e.g. an
abliterated or fine-tuned original checkpoint) with a flat config whose
top-level ``model_type`` is ``qwen3_5_text``. mlx-lm has no module of that
name, but its ``qwen3_5`` one already reads the flat config and the
``model.language_model.*`` weight names.
"""

import importlib.util

import mlx.core as mx
from mlx.utils import tree_flatten

from applerum.engine.backports import install_mlx_lm_backports

_TINY_CONFIG = {
    "model_type": "qwen3_5_text",
    "hidden_size": 32,
    "num_hidden_layers": 4,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "vocab_size": 64,
}


def _classes():
    install_mlx_lm_backports()
    from mlx_lm.utils import _get_classes

    return _get_classes(_TINY_CONFIG)


def test_registration_resolves_qwen3_5_text_model_type():
    install_mlx_lm_backports()
    assert importlib.util.find_spec("mlx_lm.models.qwen3_5_text") is not None


def test_resolves_to_the_qwen3_5_model():
    from mlx_lm.models import qwen3_5

    model_cls, args_cls = _classes()
    assert model_cls is qwen3_5.Model
    assert args_cls is qwen3_5.ModelArgs


def test_loads_a_transformers_layout_checkpoint():
    model_cls, args_cls = _classes()
    reference = model_cls(args_cls.from_dict(_TINY_CONFIG))
    mx.eval(reference.parameters())

    # Rebuild the checkpoint as transformers writes it: `model.language_model.*`
    # names, the head at the top level, torch conv layout, norms stored as w - 1.
    hf_weights = {}
    norm_suffixes = (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        "model.norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    )
    for name, value in tree_flatten(reference.parameters()):
        if name.endswith("conv1d.weight"):
            value = value.moveaxis(1, 2)
        elif name.endswith(norm_suffixes):
            value = value - 1.0
        if name.startswith("language_model.model."):
            name = "model.language_model." + name[len("language_model.model.") :]
        else:
            assert name == "language_model.lm_head.weight", name
            name = "lm_head.weight"
        hf_weights[name] = value

    model = model_cls(args_cls.from_dict(_TINY_CONFIG))
    model.load_weights(list(model.sanitize(hf_weights).items()), strict=True)

    prompt = mx.array([[1, 2, 3, 4, 5, 6]])
    assert mx.allclose(model(prompt), reference(prompt), atol=1e-5).item()


def test_detected_as_a_text_model(tmp_path):
    import json
    from unittest.mock import patch

    from applerum.engine.model_manager import ModelManager

    config = tmp_path / "config.json"
    config.write_text(json.dumps(_TINY_CONFIG))
    mgr = ModelManager.__new__(ModelManager)  # bypass __init__
    mgr.store = None
    with patch("huggingface_hub.hf_hub_download", return_value=str(config)):
        assert mgr._detect_model_kind("some/repo") == "text"

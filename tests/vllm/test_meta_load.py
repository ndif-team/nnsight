"""The meta tree skips the loader's weight post-processing.

vLLM's ``BaseModelLoader.load_model`` ends by post-processing weights, which reads
their values: ``finalize_layerwise_processing`` for online quantization, then
``process_weights_after_loading``. These tests run the real ``load_model`` on a
two-layer tree whose quantize method reads a scale with ``.item()``, the way FP8
requantization does, and check that ``VLLM._meta_weights`` skips both steps on
meta and calls both through on a real device. CPU only.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

pytest.importorskip("vllm")

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader import base_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

from nnsight.modeling.vllm import VLLM


class _ReadsScale(QuantizeMethodBase):
    def __init__(self, online):
        self.uses_meta_device = online

    def create_weights(self, *args, **kwargs):
        pass

    def apply(self, *args, **kwargs):
        pass

    def process_weights_after_loading(self, layer):
        if layer.weight_scale.max().item() > 0:  # raises on meta
            layer.weight_scale = torch.nn.Parameter(layer.weight_scale * 2)


class _Loader(BaseModelLoader):
    def __init__(self, online):
        super().__init__(SimpleNamespace(device=None))
        self.online = online

    def download_model(self, model_config):
        pass

    def load_weights(self, model, model_config):
        pass

    def create_model(self, vllm_config, model_config, prefix=""):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        for layer in model:
            layer.quant_method = _ReadsScale(self.online)
            layer.weight_scale = torch.nn.Parameter(torch.ones(4))
        return model


def _load(device, online=False):
    config = SimpleNamespace(
        device_config=SimpleNamespace(device=device),
        load_config=SimpleNamespace(device=device),
        quant_config=None,
    )
    model_config = SimpleNamespace(
        dtype=torch.float32,
        quantization="fp8",
        word_embeddings_untied_by_checkpoint=False,
    )
    return _Loader(online).load_model(config, model_config)


class TestMetaWeights:
    def test_offline_quantized_meta_load_skips_post_processing(self):
        with pytest.raises(RuntimeError, match="meta"):
            _load("meta")
        with VLLM._meta_weights():
            model = _load("meta")
        assert [name for name, _ in model.named_modules()] == ["", "0", "1"]
        assert all(layer.weight.is_meta and layer.weight_scale.is_meta for layer in model)

    def test_online_quantized_meta_load_skips_finalize(self):
        finalize = mock.Mock()
        with mock.patch.object(base_loader, "finalize_layerwise_processing", finalize):
            with VLLM._meta_weights():
                _load("meta", online=True)
        finalize.assert_not_called()

    def test_real_device_load_calls_both_steps(self):
        finalize = mock.Mock()
        with mock.patch.object(base_loader, "finalize_layerwise_processing", finalize):
            with VLLM._meta_weights():
                model = _load("cpu", online=True)
        finalize.assert_called_once_with(model, mock.ANY)
        # The real process_weights_after_loading ran the quantize method.
        assert all(torch.equal(layer.weight_scale, torch.full((4,), 2.0)) for layer in model)

    def test_restores_loader_steps_on_exit_and_on_error(self):
        originals = (
            base_loader.process_weights_after_loading,
            base_loader.finalize_layerwise_processing,
        )
        with VLLM._meta_weights():
            _load("meta", online=True)
        with mock.patch.object(_Loader, "load_weights", side_effect=ValueError):
            with pytest.raises(ValueError), VLLM._meta_weights():
                _load("meta", online=True)
        assert (
            base_loader.process_weights_after_loading,
            base_loader.finalize_layerwise_processing,
        ) == originals

    def test_real_device_buffer_only_module_still_calls_finalize(self):
        finalize = mock.Mock()
        module = torch.nn.Module()
        module.register_buffer("buf", torch.ones(4))
        with mock.patch.object(base_loader, "finalize_layerwise_processing", finalize):
            with VLLM._meta_weights():
                base_loader.finalize_layerwise_processing(module, SimpleNamespace())
        finalize.assert_called_once()

    def test_load_meta_builds_online_fp8_checkpoint(self):
        model = VLLM("Qwen/Qwen2.5-0.5B", quantization="fp8")._module
        qkv = model.model.layers[0].self_attn.qkv_proj
        assert qkv.quant_method.uses_meta_device
        assert all(param.is_meta for param in model.parameters())

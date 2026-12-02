"""Load a truncated Qwen3 model and capture MLP-side activations."""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class StopForward(Exception):
    """Raised from a hook once the deepest captured layer has produced its neurons."""


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_truncated(name: str, max_layer: int, dtype=torch.bfloat16, device: str = "cpu") -> nn.Module:
    """Load the base model with only blocks 0..max_layer (later weights are never materialized)."""
    cfg = AutoConfig.from_pretrained(name)
    n = max_layer + 1
    if n > cfg.num_hidden_layers:
        raise ValueError(f"layer {max_layer} out of range for {cfg.num_hidden_layers}-layer model")
    cfg.num_hidden_layers = n
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:n]
    model = AutoModel.from_pretrained(name, config=cfg, dtype=dtype, device_map=device)
    assert cfg.hidden_act == "silu", cfg.hidden_act
    return model.eval()


class MLPCapture:
    """Records, at each chosen layer:

    h: residual stream entering the MLP sublayer (input to post_attention_layernorm)
    x: post_attention_layernorm output, i.e. what the MLP reads
    n: neuron activations silu(gate x) * (up x), i.e. the input to down_proj

    The forward pass stops right after the deepest layer's neurons are computed.
    """

    def __init__(self, model: nn.Module, layers: list[int]):
        self.layers = sorted(set(layers))
        self.acts: dict[int, dict[str, torch.Tensor]] = {}
        self._handles = []
        for L in self.layers:
            block = model.layers[L]
            self._handles.append(block.post_attention_layernorm.register_forward_hook(self._norm_hook(L)))
            last = L == self.layers[-1]
            self._handles.append(block.mlp.down_proj.register_forward_pre_hook(self._down_hook(L, last)))

    def _norm_hook(self, L: int):
        def hook(_mod, inputs, output):
            self.acts[L] = {"h": inputs[0], "x": output}

        return hook

    def _down_hook(self, L: int, last: bool):
        def hook(_mod, inputs):
            self.acts[L]["n"] = inputs[0]
            if last:
                raise StopForward

        return hook

    @torch.no_grad()
    def run(self, model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.acts = {}
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except StopForward:
            pass
        return self.acts

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

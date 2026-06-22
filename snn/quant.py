from copy import deepcopy
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn


def copy_model(model: nn.Module) -> nn.Module:
    result = deepcopy(model)
    for result_layer, original_layer in zip(result.modules(), model.modules()):
        if isinstance(result_layer, (nn.Linear, nn.Conv2d)):
            if hasattr(original_layer.weight, 'scale'):
                result_layer.weight.scale = deepcopy(original_layer.weight.scale)
    return result


def quantized_weights(weights: torch.Tensor, bit) -> Tuple[torch.Tensor, float]:
    flat = weights.view(-1)
    total_range = 2 * torch.max(torch.abs(flat))
    scale = (2 ** (bit - 1.) - 1 - (-2 ** (bit - 1.))) / total_range
    q_weight = torch.clamp(torch.round(scale * weights), -2 ** (bit - 1.), 2 ** (bit - 1.) - 1)
    return q_weight, scale.item()


def quantize_layer_weights(model: nn.Module, device, bit):
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            q_layer_data, scale = quantized_weights(layer.weight.data, bit)
            q_layer_data = q_layer_data.to(device)
            layer.weight.data = q_layer_data
            layer.weight.scale = scale
            if (q_layer_data < -128).any() or (q_layer_data > 127).any():
                raise Exception(
                    f"Quantized weights of {layer.__class__.__name__} layer include values out of bounds for an 8-bit signed integer")
            if (q_layer_data != q_layer_data.round()).any():
                raise Exception(
                    f"Quantized weights of {layer.__class__.__name__} layer include non-integer values")




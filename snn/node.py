import torch
from .util import MemoryModule


class atan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha=2.0):
        if x.requires_grad:
            ctx.save_for_backward(x)
            ctx.alpha = alpha
        out = torch.zeros_like(x)
        out[x > 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors[0]
        grad = ctx.alpha / (1 + (input * ctx.alpha * 0.5 * 3.141592653589793) ** 2) / 2
        return grad * grad_output.clone(), None


class reset_mem(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, vth):
        output = input.clone()
        output[input > vth] -= vth
        return output
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone(), None


class LIFNode(MemoryModule):
    def __init__(self, tau: float = 2., v_threshold: float = 1., v_reset: float = 0.):
        assert isinstance(tau, float) and tau > 1.
        super().__init__()
        self.tau = tau
        self.register_memory('v', 0 if v_reset is None else v_reset)
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        self.surrogate_function = atan.apply
        self.reset_function = reset_mem.apply

    def v_float_to_tensor(self, x: torch.Tensor):
        if isinstance(self.v, float):
            self.v = torch.full_like(x.data, self.v)

    def neuronal_charge(self, x: torch.Tensor, pre_mem: torch.Tensor):
        return (pre_mem + x) / self.tau

    def neuronal_fire(self, x: torch.Tensor):
        return self.surrogate_function(x - self.v_threshold)

    def neuronal_reset(self, x: torch.Tensor):
        return self.reset_function(x, self.v_threshold)

    def single_step_forward(self, x: torch.Tensor):
        self.v_float_to_tensor(x)
        self.v = self.neuronal_charge(x, self.v)
        spike = self.neuronal_fire(self.v)
        self.v = self.neuronal_reset(self.v)
        return spike

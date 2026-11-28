
"""Binary graph parameters with straight-through gradients."""
import torch


class _BinarySTE(torch.autograd.Function):
    @staticmethod
    def forward(context, omega):
        context.save_for_backward(omega)
        return (omega < 0).to(omega.dtype)

    @staticmethod
    def backward(context, grad):
        (omega,) = context.saved_tensors
        return -0.5 * grad * (omega.abs() <= 1).to(omega.dtype)


def StraightThrough(omega):
    return _BinarySTE.apply(omega)

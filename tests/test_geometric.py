import torch

from model.geometric import geometric_update, reference_geometric_update


def run_and_grad(function, values):
    x, k, delta = [value.detach().clone().requires_grad_(True) for value in values]
    output = function(x, k, delta)
    gradients = torch.autograd.grad(output.square().mean(), (x, k, delta))
    return output, gradients


def test_addcmul_matches_reference_output_and_gradients():
    torch.manual_seed(11)
    values = (
        torch.randn(2, 7, 16),
        torch.randn(2, 7, 16),
        torch.randn(2, 7, 1),
    )
    reference_output, reference_gradients = run_and_grad(reference_geometric_update, values)
    optimized_output, optimized_gradients = run_and_grad(geometric_update, values)

    torch.testing.assert_close(optimized_output, reference_output)
    for optimized, reference in zip(optimized_gradients, reference_gradients):
        torch.testing.assert_close(optimized, reference)

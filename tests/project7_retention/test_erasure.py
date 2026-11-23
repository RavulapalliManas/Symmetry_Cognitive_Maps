"""Known-answer test of analysis/weights/erasure.py: the input-side product equals the autograd Jacobian with
respect to the input on the network's LayerNorm-ReLU cell."""
import torch

from project7_retention.analysis.weights import erasure as er


def test_input_jvp_equals_autograd():
    from utils.thetaRNN import LayerNormRNNCellEager
    torch.manual_seed(0)
    cell = LayerNormRNNCellEager(9, 30).double()

    def step(x, h):
        return cell(x, torch.zeros(len(h), 30, dtype=h.dtype), (h, 0))[0]
    g = torch.Generator().manual_seed(1)
    x, h, v = (torch.randn(2, 9, generator=g, dtype=torch.float64), torch.rand(2, 30, generator=g, dtype=torch.float64),
               torch.randn(2, 9, generator=g, dtype=torch.float64))
    out = er.input_jvp(step, x, h, v)
    for i in range(2):
        J = torch.autograd.functional.jacobian(lambda xx: step(xx[None], h[i:i + 1])[0], x[i])
        assert torch.allclose(out[i], J @ v[i], atol=1e-10)

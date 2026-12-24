"""Batched tanh networks x (G, B, d) -> (G, B, d) with their Jacobians in forward mode."""
import torch
import torch.nn as nn


class Drift(nn.Module):
    """G independent MLPs with common initial weights; depth 0 gives a linear drift."""

    def __init__(self, G, d=1, width=32, depth=2):
        super().__init__()
        dims = [d] + [width] * depth + [d]
        self.W, self.b = nn.ParameterList(), nn.ParameterList()
        for a, c in zip(dims[:-1], dims[1:]):
            w0 = torch.empty(a, c)
            nn.init.xavier_uniform_(w0)
            self.W.append(nn.Parameter(w0[None].repeat(G, 1, 1)))
            self.b.append(nn.Parameter(torch.zeros(G, 1, c)))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.W) - 1:
                x = torch.tanh(x)
        return x

    def with_jac(self, x):
        """f(x) and J[..., a, b] = d f_b / d x_a (row: input, column: output)."""
        G, B, d = x.shape
        t = None
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, w)
            t = w[:, None].expand(G, B, -1, -1) if t is None else torch.bmm(t.reshape(G, B * d, -1), w).reshape(G, B, d, -1)
            if i < len(self.W) - 1:
                x = torch.tanh(x)
                t = t * (1.0 - x * x).unsqueeze(-2)
        return x, t


class LinearPlus(nn.Module):
    """Linear drift x A + c plus a network whose output layer starts at zero, so that training starts at a given linear model."""

    def __init__(self, net, A, c):
        super().__init__()
        self.net, self.A, self.c = net, nn.Parameter(A), nn.Parameter(c)          # A (G, d, d) with row input and column output, c (G, 1, d)
        with torch.no_grad():
            net.W[-1].zero_(); net.b[-1].zero_()

    def forward(self, x):
        return self.net(x) + torch.baddbmm(self.c, x, self.A)

    def with_jac(self, x):
        f, J = self.net.with_jac(x)
        return f + torch.baddbmm(self.c, x, self.A), J + self.A[:, None]


class Analytic(nn.Module):
    """Wraps a known drift f and its Jacobian (input row, output column); used for exact checks."""

    def __init__(self, f, jac):
        super().__init__()
        self.f, self.j = f, jac

    def forward(self, x):
        return self.f(x)

    def with_jac(self, x):
        return self.f(x), self.j(x)

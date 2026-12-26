"""Online neural control variate for a fixed, two-phase HEX8 demonstration."""

import torch
from torch import nn


class PhysicsOperator(nn.Module):
    """Load-linear branch and coordinate trunk with a residual snapshot fit.

    At inference, predict N(p) + W(p) @ (U - N(P)), where P,U are only
    previously assimilated parameter/field pairs. Training minimizes the
    error on the next, unseen group, with gradients through both network terms.
    The fit is mesh-specific: instantiate a fresh model per mesh.
    """

    capacity = 64
    degree = 12

    def __init__(self, width):
        super().__init__()
        self.rank = width
        self.branch = nn.Sequential(
            nn.Linear(1, width), nn.GELU(), nn.Linear(width, width * 9)
        )
        self.trunk = nn.Sequential(
            nn.Linear(3, width), nn.GELU(), nn.Linear(width, width)
        )
        for name in ("params", "fields", "mapping"):
            self.register_buffer(name, None, persistent=False)

    @staticmethod
    def normalized(p):
        # Both stiffnesses are linear in their modulus. Scaling both moduli
        # by a common factor must scale the response by its reciprocal.
        a, b = p[:, :1].sqrt(), p[:, 1:2].sqrt()
        return (a - b) / (a + b), p[:, 2:] / (0.01 * a * b)

    def features(self, p):
        q, load = self.normalized(p.double())
        powers = q ** torch.arange(self.degree + 1, device=p.device)
        return (powers[:, :, None] * load[:, None, :]).flatten(1)

    @torch.no_grad()
    def observe(self, p, u):
        """Assimilate an accepted group AFTER all optimizer steps on it."""
        if (
            p.ndim != 2
            or p.shape[1] != 5
            or u.ndim != 2
            or len(p) != len(u)
            or not len(p)
        ):
            raise ValueError("expected aligned parameter and displacement matrices")
        if self.fields is not None and u.size(1) != self.fields.size(1):
            raise ValueError("mesh size changed, reset the operator first")
        params = p.double()
        fields = u.double() / 0.01
        if self.params is not None:
            params = torch.cat((self.params, params))
            fields = torch.cat((self.fields, fields))
        self.params = params[-self.capacity :].clone()
        self.fields = fields[-self.capacity :].clone()
        # Augmented QR avoids squaring the condition number of the feature
        # matrix. Only fit one small map; never factorize a field-sized matrix.
        h = self.features(self.params)
        m, k = h.shape
        a = torch.cat((h, 1e-9 * torch.eye(k, device=h.device, dtype=h.dtype)))
        b = torch.eye(m + k, m, device=h.device, dtype=h.dtype)
        self.mapping = torch.linalg.lstsq(a, b, driver="gels").solution.contiguous()

    def _coefficients(self, p):
        if torch.is_grad_enabled():
            q, load = self.normalized(p.float())
            values = self.branch(q).float()
        else:
            # The two network terms can nearly cancel after the training
            # window fills. Evaluate only this small branch at FP64 here.
            q, load = self.normalized(p.double())
            left, activation, right = self.branch
            hidden = activation(
                nn.functional.linear(q, left.weight.double(), left.bias.double())
            )
            values = nn.functional.linear(
                hidden, right.weight.double(), right.bias.double()
            )
        transforms = values.reshape(-1, 3, self.rank, 3)
        return (transforms * load[:, :, None, None]).sum(1)

    def forward(self, p, xyz, *, snapshots_only=False):
        """Output displacement divided by .01 on the original node ordering."""
        if self.fields is not None and self.fields.size(1) != 3 * len(xyz):
            raise ValueError("mesh size changed, reset the operator first")
        if self.params is not None:
            weights = self.features(p) @ self.mapping
            baseline = (weights @ self.fields).reshape(len(p), len(xyz), 3)
            if snapshots_only:
                return baseline
            # Both neural terms share the same coordinate trunk. Combine
            # their branch coefficients before constructing the full field.
            coeff = self._coefficients(torch.cat((p, self.params)))
            current = coeff[: len(p)].double()
            correction = weights @ coeff[len(p) :].double().flatten(1)
            delta = (current - correction.reshape_as(current)).float()
        else:
            if snapshots_only:
                raise ValueError("no snapshot data")
            delta = self._coefficients(p).float()
            baseline = 0.0
        trunk = self.trunk(xyz.float())
        return (
            baseline
            + torch.einsum("nr,brc->bnc", trunk, delta) * xyz[None, :, :1].float()
        )

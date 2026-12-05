"""Simplified LLG residual used as the training regularizer, Eqs. (15)-(17)."""
import torch

from config import ALPHA, DT_DATA, GAMMA, MS, MU0


def llg_residual(m, hx, hz, h0, dt=DT_DATA):
    """Transverse LLG residual at the interior samples, in units of magnetization per retained step.

    m: predicted (Mx, Mz) in A/m, [batch, L, 2]; the longitudinal component is approximated by Ms.
    hx, hz: ARTEMIS transverse fields at the probe in A/m, [batch, L]. h0: bias in A/m, [batch].
    Returns dt * (r_x, r_z) for k = 1 ... L-2, [batch, L-2, 2].
    """
    d = (m[:, 2:] - m[:, :-2]) / (2 * dt)               # centered difference, Eq. (15)
    dx, dz = d[..., 0], d[..., 1]
    mx, mz = m[:, 1:-1, 0], m[:, 1:-1, 1]
    hx, hz, h0 = hx[:, 1:-1], hz[:, 1:-1], h0[:, None]
    # M = (Mx, Ms, Mz), H_eff = (Hx, H0, Hz):
    # (M x H)_x = Ms Hz - Mz H0, (M x H)_z = Mx H0 - Ms Hx, (M x D)_x = Ms Dz, (M x D)_z = -Ms Dx
    rx = dx - MU0 * GAMMA * (MS * hz - mz * h0) - ALPHA * dz
    rz = dz - MU0 * GAMMA * (mx * h0 - MS * hx) + ALPHA * dx
    return dt * torch.stack((rx, rz), -1)


def llg_loss(m, hx, hz, h0):
    """L_phy, Eq. (17): mean over interior samples of r_x^2 + r_z^2."""
    return llg_residual(m, hx, hz, h0).pow(2).sum(-1).mean()

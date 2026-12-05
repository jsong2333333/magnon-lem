"""ESPRIT estimation of damped oscillation frequencies and quality factors."""
import numpy as np
from scipy.linalg import hankel


def esprit(y, n_modes, order, dt):
    """Frequencies (Hz) and quality factors of the n_modes dominant damped oscillations in a real signal.

    A real damped mode A exp(-Gamma t) cos(omega t) contributes the conjugate pair
    z = exp((-Gamma +/- i omega) dt) to the signal subspace of dimension 2 * n_modes.
    Q = omega / (2 Gamma). Modes are returned in order of increasing frequency; missing ones are NaN.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    x = hankel(y)[:order, :n - order + 1]
    r = x @ x.T / (n - order + 1)
    _, vec = np.linalg.eigh(r)
    signal = vec[:, -2 * n_modes:]
    phi = np.linalg.pinv(signal[:-1]) @ signal[1:]
    z = np.linalg.eigvals(phi)
    z = z[np.angle(z) > 0]
    omega = np.angle(z) / dt
    gamma = -np.log(np.abs(z)) / dt
    keep = np.argsort(omega)
    freq, q = omega[keep] / (2 * np.pi), omega[keep] / (2 * gamma[keep])
    out = np.full((n_modes, 2), np.nan)
    m = min(n_modes, len(freq))
    out[:m, 0], out[:m, 1] = freq[:m], q[:m]
    return out

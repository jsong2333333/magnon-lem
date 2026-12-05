"""Shared constants, data loaders and spectral processing for the figure scripts."""
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "simulation"
FIGURES = ROOT / "figures"

DT = 2.93986592895520e-15   # ARTEMIS time step (s)
N_STEPS = 1_700_000         # time steps per run
F0 = 16.0e9                 # centre frequency of the excitation pulse (Hz)
TP = 1.0 / F0               # Gaussian width of the excitation pulse (s)
FIRST = 599                 # first raw sample used in every spectrum (MATLAB index 600)
SIDELOBE_DB = 30.0          # Chebyshev window side-lobe attenuation


def input_pulse(t):
    """Gaussian-modulated cosine applied at the feed (unit amplitude)."""
    return np.exp(-(t - 3 * TP) ** 2 / (2 * TP ** 2)) * np.cos(2 * np.pi * F0 * t)


def chebwin(n, at):
    """Dolph-Chebyshev window, identical to MATLAB ``chebwin(n, at)``.

    The window is normalised to its largest sample. For the long records used
    here that is the end sample, so the interior of the window is of order
    1e-5; all amplitudes in the paper carry this normalisation.
    """
    order = n - 1.0
    beta = np.cosh(np.arccosh(10.0 ** (at / 20.0)) / order)
    k = np.arange(n)
    x = beta * np.cos(np.pi * k / n)
    p = np.empty(n)
    inside = np.abs(x) <= 1
    p[inside] = np.cos(order * np.arccos(x[inside]))
    p[x > 1] = np.cosh(order * np.arccosh(x[x > 1]))
    p[x < -1] = (2 * (n % 2) - 1) * np.cosh(order * np.arccosh(-x[x < -1]))
    if n % 2:
        w = np.real(np.fft.fft(p))[: (n + 1) // 2]
        w = np.concatenate((w[:0:-1], w))
    else:
        w = np.real(np.fft.fft(p * np.exp(1j * np.pi / n * k)))[: n // 2 + 1]
        w = np.concatenate((w[:0:-1], w[1:]))
    return w / w.max()


@lru_cache(maxsize=None)
def _window(n_raw):
    return chebwin(n_raw, SIDELOBE_DB)


def load_sweep(excitation):
    """Load the Ex probe signal of one bias sweep.

    Returns ``(bias, steps, ex, n_raw)``: bias fields in Oe, the raw step index
    of every stored sample, ``ex[i_bias, i_step]`` in V/m (nan where a run is
    shorter) and the number of raw samples of each run.
    """
    path = DATA / f"Ex_probe_{excitation}.csv"
    with open(path) as fh:
        bias = np.array([int(name[1:]) for name in fh.readline().strip().split(",")[1:]])
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    runs = np.genfromtxt(DATA / "runs.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    n_raw = {int(r["H0_Oe"]): int(r["raw_samples"]) for r in runs if r["excitation"] == excitation}
    return bias, table[:, 0].astype(int), table[:, 1:].T, np.array([n_raw[h] for h in bias])


def spectrum(ex, steps, n_raw, stride=1000, n_zeros=100_000):
    """Amplitude spectrum of one probe signal, as computed for the paper.

    MATLAB equivalent::

        Ex_wind = Ex .* chebwin(length(Ex), 30).';
        Ex_ext  = [Ex_wind(600:stride:end), zeros(1, n_zeros)];
        S       = abs(fft(Ex_ext, NFFT)) / NFFT;     % NFFT = 1700000/stride + n_zeros

    ``stride`` must be a multiple of the 1000-step spacing of the stored
    samples. Returns ``(frequency in GHz, S)``.
    """
    keep = ((steps - FIRST) % stride == 0) & np.isfinite(ex)
    x = ex[keep] * _window(n_raw)[steps[keep]]
    nfft = N_STEPS // stride + n_zeros
    amplitude = np.abs(np.fft.rfft(x, n=nfft)) / nfft
    return np.fft.rfftfreq(nfft, d=stride * DT) / 1e9, amplitude


def spectral_map(excitation, stride, n_zeros, f_range=(13.0, 18.0), max_points=1500):
    """Spectra of a whole bias sweep, restricted to ``f_range`` (GHz).

    Returns ``(bias, frequency, S)`` with ``S[i_bias, i_frequency]``. The
    zero-padded spectra are oversampled, so at most ``max_points`` frequency
    samples are kept for plotting.
    """
    bias, steps, ex, n_raw = load_sweep(excitation)
    rows = []
    for signal, n in zip(ex, n_raw):
        freq, amplitude = spectrum(signal, steps, n, stride, n_zeros)
        sel = np.flatnonzero((freq >= f_range[0]) & (freq <= f_range[1]))
        sel = sel[:: max(1, len(sel) // max_points)]
        rows.append(amplitude[sel])
    return bias, freq[sel], np.array(rows)


def save(fig, name):
    """Write ``figures/<name>.png`` and ``figures/<name>.pdf``."""
    FIGURES.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved figures/{name}.png and .pdf")

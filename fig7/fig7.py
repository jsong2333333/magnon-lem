"""Extended Data Fig. 7: simulated electric-field spectra versus the analytical model."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from magnon_photon import DATA, save, spectral_map

UPSAMPLE = 4                              # bias-axis refinement of panel (a)
CONTOUR_LEVELS = np.arange(0.02, 0.75, 0.1)
MAP_SCALE = 2e8                           # same colour scale as Fig. 2(e)


def pchip(x, y, xq):
    """Shape-preserving cubic interpolation along axis 0 (MATLAB ``interp1(..., 'pchip')``)."""
    h = np.diff(x)[:, None]
    slope = np.diff(y, axis=0) / h
    d = np.zeros_like(y)
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    monotone = slope[:-1] * slope[1:] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        d[1:-1] = np.where(monotone, (w1 + w2) / (w1 / slope[:-1] + w2 / slope[1:]), 0.0)
    for end, (h0, h1, s0, s1) in ((0, (h[0], h[1], slope[0], slope[1])),
                                  (-1, (h[-1], h[-2], slope[-1], slope[-2]))):
        e = ((2 * h0 + h1) * s0 - h0 * s1) / (h0 + h1)
        e = np.where(np.sign(e) != np.sign(s0), 0.0, e)
        d[end] = np.where((np.sign(s0) != np.sign(s1)) & (np.abs(e) > 3 * np.abs(s0)), 3 * s0, e)
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    t = ((xq - x[i]) / h[i, 0])[:, None]
    return ((2 * t**3 - 3 * t**2 + 1) * y[i] + (t**3 - 2 * t**2 + t) * h[i] * d[i]
            + (-2 * t**3 + 3 * t**2) * y[i + 1] + (t**3 - t**2) * h[i] * d[i + 1])


def load_theory():
    """Analytical absorption spectrum, normalised to its maximum: bias (Oe), frequency (GHz), value."""
    bias, freq, value = np.loadtxt(DATA / "theory_magnon_polariton.csv", delimiter=",", unpack=True)
    bias_axis, freq_axis = np.unique(bias), np.unique(freq) / 1e9
    value = np.abs(value).reshape(bias_axis.size, freq_axis.size)
    return bias_axis, freq_axis, value / value.max()


def style(ax, xticks):
    ax.set(xlim=(1500, 2600), ylim=(13, 18), xticks=xticks,
           xlabel="Magnetic DC Bias (Oersted)", ylabel="Frequency (GHz)")


def main():
    bias, freq, simulation = spectral_map("Ein1", stride=5000, n_zeros=1_000_000)
    bias_t, freq_t, theory = load_theory()

    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=0.55, wspace=0.3)
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]),
                        fig.add_subplot(grid[1, 1]))

    # (a) normalised simulation in grey scale with theory contours
    fine_bias = np.linspace(bias[0], bias[-1], UPSAMPLE * bias.size)
    smooth = pchip(bias.astype(float), simulation / simulation.max(), fine_bias)
    mesh = ax_a.pcolormesh(fine_bias, freq, (smooth / smooth.max()).T, cmap="gray_r", vmin=0,
                           vmax=1, shading="gouraud", rasterized=True)
    ax_a.contour(bias_t, freq_t, theory.T, levels=CONTOUR_LEVELS, colors="r", linestyles="--",
                 linewidths=1)
    fig.colorbar(mesh, ax=ax_a, pad=0.02)
    style(ax_a, [1500, 2000, 2500])
    ax_a.set_title("Normalized electric field", fontweight="bold")
    ax_a.legend(handles=[Line2D([], [], marker="s", ls="", color="0.5", ms=9, label="Simulation"),
                         Line2D([], [], color="r", ls="--", label="Theory")],
                loc="upper left", fancybox=False, edgecolor="k")

    # (b) simulation and (c) theory
    ax_b.pcolormesh(bias, freq, MAP_SCALE * simulation.T, cmap="hot", vmin=0, vmax=1.5e-8,
                    shading="gouraud", rasterized=True)
    ax_c.pcolormesh(bias_t, freq_t, theory.T, cmap="hot", vmin=0, vmax=1, shading="gouraud",
                    rasterized=True)
    for ax, title in ((ax_b, "Simulation"), (ax_c, "Theory")):
        style(ax, np.arange(1500, 2600, 200))
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")

    for ax, label, x in ((ax_a, "a", -0.13), (ax_b, "b", -0.08), (ax_c, "c", -0.08)):
        ax.text(x, 1.02, f"({label})", transform=ax.transAxes, fontweight="bold")
    save(fig, "Fig7")


if __name__ == "__main__":
    main()

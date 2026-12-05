"""Fig. 2(b)-(e): input pulse, probe time traces and electric-field spectra.

Panels (a) and (f) are images, see ``data/fig2_field_maps/``.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

from magnon_photon import DATA, DT, N_STEPS, input_pulse, load_sweep, save, spectral_map, spectrum

H0 = 2050                 # bias field of panels (b)-(d), Oe
M_SAMPLING = 500          # time steps between magnetization samples

# Factors between the FFT output of ``spectrum`` and the published axis values.
LINE_SCALE = 1e7          # panel (d): stride 1000, 1e5 zeros
MAP_SCALE = 2e8           # panel (e): stride 5000, 1e6 zeros


def sci_axis(axis):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    axis.set_major_formatter(formatter)


def panel_b(ax):
    steps = np.arange(M_SAMPLING, N_STEPS + 1, M_SAMPLING)
    ax.plot(steps * DT * 1e9, input_pulse((steps - 1) * DT), color="b", lw=0.8)
    ax.set(xlim=(0, 5), ylim=(-1, 1), yticks=[-1, -0.5, 0, 0.5, 1],
           xlabel="time (ns)", ylabel=r"E$_{x,\,\mathrm{input}}$ (V/m)")


def panel_c(ax):
    step, ex = np.loadtxt(DATA / "Ex_trace_H2050.csv", delimiter=",", skiprows=1, unpack=True)
    # Magnetization probe at mesh index (60, 125, 505): the file holds component 8 (Mz),
    # one row per 500 steps starting at step 0. The published axis label is "Mx".
    m = np.loadtxt(DATA / "M_probe_H2050_60_125_Mz.txt", usecols=4)[1:]
    t_m = M_SAMPLING * np.arange(1, m.size + 1) * DT

    ax.plot((step + 1) * DT * 1e9, ex, color="k", lw=0.6)
    ax.set(xlim=(0, 5), ylim=(-1.5e-8, 1.5e-8), yticks=[-1e-8, 0, 1e-8],
           xlabel="time (ns)", ylabel="Ex (V/m)")
    sci_axis(ax.yaxis)

    ax_m = ax.twinx()
    ax_m.plot(t_m * 1e9, m, color="r", lw=1.0)
    ax_m.set(ylim=(-1.5e-4, 1.5e-4), yticks=[-1e-4, 0, 1e-4])
    ax_m.set_ylabel("Mx (A/m)", color="r", labelpad=8)
    ax_m.tick_params(axis="y", colors="r")
    ax_m.spines["right"].set_color("r")
    sci_axis(ax_m.yaxis)
    ax_m.yaxis.get_offset_text().set_color("r")


def panel_d(ax):
    bias, steps, ex, n_raw = load_sweep("Ein1")
    i = list(bias).index(H0)
    freq, amplitude = spectrum(ex[i], steps, n_raw[i], stride=1000, n_zeros=100_000)
    amplitude = LINE_SCALE * amplitude
    ax.plot(freq, amplitude, color="k", lw=0.8)
    ax.set(xlim=(13.5, 17), ylim=(0, amplitude.max()), xlabel="frequency (GHz)",
           yticks=[0, 0.6e-8, 1.2e-8], yticklabels=["0", "0.6e-8", "1.2e-8"])


def panel_e(ax, fig):
    bias, freq, amplitude = spectral_map("Ein1", stride=5000, n_zeros=1_000_000)
    mesh = ax.pcolormesh(bias, freq, MAP_SCALE * amplitude.T, cmap="hot", vmin=0, vmax=1.5e-8,
                         shading="gouraud", rasterized=True)
    ax.set(xlim=(1500, 2600), ylim=(13, 18), xticks=np.arange(1500, 2601, 100),
           xlabel="Magnetic DC Bias (Oersted)", ylabel="Frequency (GHz)")
    ax.tick_params(axis="x", labelrotation=45)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    cax = ax.inset_axes([-0.09, 0.0, 0.035, 0.95])
    ticks = np.arange(0, 1.51, 0.25)
    cbar = fig.colorbar(mesh, cax=cax, ticks=ticks * 1e-8)
    cbar.set_ticklabels([f"{t:g}" for t in ticks])
    cax.yaxis.set_ticks_position("left")
    cax.set_title(r"$\times10^{-8}$", fontsize=10)


def main():
    fig = plt.figure(figsize=(12, 7.5))
    grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.05], hspace=0.6, wspace=0.42)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]),
            fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[:2, 1])]
    panel_b(axes[0])
    panel_c(axes[1])
    panel_d(axes[2])
    panel_e(axes[3], fig)
    for ax, label, x in zip(axes, "bcde", (-0.16, -0.16, -0.16, -0.22)):
        ax.text(x, 1.05, f"({label})", transform=ax.transAxes, fontsize=14)
    save(fig, "Fig2_b-e")


if __name__ == "__main__":
    main()

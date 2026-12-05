"""Extended Data Fig. 8: electric-field spectra for increasing excitation strength.

One column per excitation. Top: |Ex| spectrum versus bias field and frequency.
Below: frequency cuts at nine bias fields.

Colour bars and y axes carry the labels of the published figure: the data are
plotted in the units returned by ``spectrum`` and each tick is given the label
(V/m) it has in the paper.
"""
import matplotlib.pyplot as plt
import numpy as np

from magnon_photon import load_sweep, save, spectral_map, spectrum

CUT_BIAS = [1900, 1950, 2000, 2050, 2100, 2150, 2200, 2250, 2300]
CUT_COLOR = (0.063, 0.275, 0.502)
E8 = r"$\times10^{-8}$"

# Per column:
#   map_fft     (stride, n_zeros) of the colour map; the cuts use (1000, 100_000)
#   gain        factor applied to the colour map before plotting
#   cbar        (colour-bar value at the top label, top label, label step)
#   cut_ticks   y tick of each cut, cut_labels its label
#   drawn_bias  bias at which each run is drawn in the colour map (default: its own)
#   cut_run     run shown in each cut (default: the run at that bias)
COLUMNS = [
    dict(excitation="Ein1", map_fft=(5000, 1_000_000), gain=4e9, vmax=3e-7,
         cbar=(3e-7, 1.5, 0.25), cbar_title=E8,
         cut_ticks=[2e-15, 2e-15, 2e-15, 1e-15, 1e-15, 2e-15, 2e-15, 2e-15, 2e-15],
         cut_labels=["1.5" + E8] * 3 + ["1" + E8] * 2 + ["1.5" + E8] * 4),
    dict(excitation="Ein2p5e9", map_fft=(1000, 1_000_000), cbar=(5.5e-7, 30, 5),
         cut_ticks=[2e-6, 5e-6, 5e-6, 5e-6, 4e-6, 2e-6, 2e-6, 2e-6, 2e-6],
         cut_labels=[30, 30, 30, 30, 24, 12, 12, 12, 12]),
    dict(excitation="Ein3p5e9", map_fft=(1000, 1_000_000), cbar=(1.8e-7, 48, 8),
         cut_ticks=[5e-7, 5e-7, 1e-6, 1e-6, 1e-6, 2e-6, 1e-6, 1e-6, 1e-6],
         cut_labels=[25, 25, 50, 50, 50, 50, 50, 50, 50]),
    dict(excitation="Ein5e9", map_fft=(1000, 1_000_000), cbar=(3.3e-7, 60, 10),
         cut_ticks=[2e-6] * 9, cut_labels=[60] * 9),
    dict(excitation="Ein1e10", map_fft=(1000, 100_000), cbar=(2.7e-5, 120, 20),
         cut_ticks=[2e-5] * 9, cut_labels=[120] * 9,
         drawn_bias=[1800, 2050, 2400], cut_run=[1800] * 9),
]


def draw_map(fig, ax, col):
    bias, freq, amplitude = spectral_map(col["excitation"], *col["map_fft"])
    amplitude = col.get("gain", 1.0) * amplitude
    mesh = ax.pcolormesh(col.get("drawn_bias", bias), freq, amplitude.T, cmap="hot", vmin=0,
                         vmax=col.get("vmax", amplitude.max()), shading="gouraud",
                         rasterized=True)
    ax.set(xlim=(1800, 2400), ylim=(13, 18), xticks=np.arange(1800, 2401, 100),
           yticks=np.arange(13, 18.1, 0.5), xlabel="Magnetic DC Bias (Oersted)")
    ax.yaxis.tick_right()
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)

    top_value, top_label, step = col["cbar"]
    labels = np.arange(0, top_label + step / 2, step)
    cax = ax.inset_axes([-0.1, 0.0, 0.04, 1.0])
    cbar = fig.colorbar(mesh, cax=cax, ticks=labels * top_value / top_label)
    cbar.set_ticklabels([f"{v:g}" for v in labels])
    cax.yaxis.set_ticks_position("left")
    cax.tick_params(labelsize=7)
    cax.set_title(col.get("cbar_title", ""), fontsize=7)


def draw_cuts(axes, col, annotate):
    bias, steps, ex, n_raw = load_sweep(col["excitation"])
    runs = col.get("cut_run", CUT_BIAS)
    for ax, h, run, tick, label in zip(axes, CUT_BIAS, runs, col["cut_ticks"], col["cut_labels"]):
        i = list(bias).index(run)
        freq, amplitude = spectrum(ex[i], steps, n_raw[i], stride=1000, n_zeros=100_000)
        band = (freq >= 13) & (freq <= 20)
        ax.plot(freq[band], amplitude[band], color=CUT_COLOR, lw=0.8)
        ax.set(xlim=(13, 20), xticks=range(13, 21), ylim=(0, max(tick, amplitude[band].max())),
               yticks=[0, tick], yticklabels=["0", label])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7, labelbottom=ax is axes[-1])
        if annotate:
            ax.text(0.98, 0.5, rf"H$_{{\mathrm{{bias}}}}$={h} Oe", transform=ax.transAxes,
                    ha="right", va="center", fontsize=9)


def main():
    fig = plt.figure(figsize=(17, 9.5))
    grid = fig.add_gridspec(11, 5, height_ratios=[5.5, 0.9] + [1] * 9, hspace=0.75, wspace=0.38)
    for j, col in enumerate(COLUMNS):
        ax_map = fig.add_subplot(grid[0, j])
        draw_map(fig, ax_map, col)
        if j == len(COLUMNS) - 1:
            ax_map.set_ylabel("Frequency (GHz)", fontsize=8)
            ax_map.yaxis.set_label_position("right")
        cuts = [fig.add_subplot(grid[k + 2, j]) for k in range(9)]
        draw_cuts(cuts, col, annotate=(j == 0))
        cuts[-1].set_xlabel(f"({'abcde'[j]})", fontsize=14, labelpad=10)
    save(fig, "Fig8")


if __name__ == "__main__":
    main()

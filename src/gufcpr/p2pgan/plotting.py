from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.signal import savgol_filter


def cm_to_inch(*size_cm: float) -> tuple[float, ...]:
    return tuple(v / 2.54 for v in size_cm)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 600,
            "svg.fonttype": "none",
        }
    )


def smooth_spectra(arr: np.ndarray, window_length: int = 17, polyorder: int = 3) -> np.ndarray:
    arr = np.asarray(arr)
    n_pts = arr.shape[1]
    w = int(window_length)
    if w % 2 == 0:
        w += 1
    if w > n_pts:
        w = n_pts if n_pts % 2 == 1 else n_pts - 1
    if w < 3 or w <= polyorder:
        return arr.copy()
    return np.array([savgol_filter(row, window_length=w, polyorder=polyorder, mode="interp") for row in arr])


def plot_loss_curve(history: dict, out_path: Path, start_i: int = 0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g_curve = np.array(history["g_losses"])
    d_curve = np.array(history["d_losses"])
    x_axis = range(len(g_curve))

    fig, ax1 = plt.subplots(figsize=cm_to_inch(7, 5), dpi=600)
    ax1.plot(list(x_axis)[start_i:], g_curve[start_i:], "#00FF7C", label="G Loss", linewidth=0.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("G Loss", color="#00FF7C")
    ax1.tick_params(axis="y", labelcolor="#00FF7C")

    ax2 = ax1.twinx()
    ax2.plot(list(x_axis)[start_i:], d_curve[start_i:], "#FF0083", label="D Loss", linewidth=0.5)
    ax2.set_ylabel("D Loss", color="#FF0083")
    ax2.tick_params(axis="y", labelcolor="#FF0083")

    plt.title("G Loss vs D Loss")
    fig.tight_layout()
    plt.savefig(out_path, format="svg", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_generated_spectra_with_zoom(
    pred_spectra: np.ndarray,
    x_axis: np.ndarray,
    out_path: Path,
    title: str,
    lo: float = 9500,
    hi: float = 11000,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_smooth = smooth_spectra(pred_spectra)
    tab20_colors = plt.cm.tab20.colors
    n_colors = len(tab20_colors)

    fig, ax = plt.subplots(1, 1, figsize=cm_to_inch(8, 6), dpi=600)
    for i in range(len(pred_smooth)):
        ax.plot(x_axis, pred_smooth[i], color=tab20_colors[i % n_colors], alpha=0.8, linewidth=0.4)

    ax.axvspan(lo, hi, color="gray", alpha=0.15)
    mask = (x_axis >= lo) & (x_axis <= hi)

    axins = inset_axes(ax, width="42%", height="42%", loc="upper right")
    x_zoom = x_axis[mask]
    for i in range(len(pred_smooth)):
        axins.plot(x_zoom, pred_smooth[i, mask], color=tab20_colors[i % n_colors], alpha=0.8, linewidth=0.4)

    y_zoom = pred_smooth[:, mask].ravel()
    y_min = float(np.min(y_zoom))
    y_max = float(np.max(y_zoom))
    pad = 0.08 * (y_max - y_min + 1e-12)
    axins.set_xlim(lo, hi)
    axins.set_ylim(y_min - pad, y_max + pad)
    axins.set_title("Zoom", fontsize=6, loc="right")
    axins.tick_params(axis="both", labelsize=6)
    axins.grid(True, alpha=0.25)

    ax.set_title(title)
    ax.set_xlabel("Wavenumber")
    ax.set_ylabel("Intensity")
    try:
        ax.indicate_inset_zoom(axins, edgecolor="#021427", linewidth=0.4)
    except Exception:
        pass

    plt.tight_layout()
    plt.savefig(out_path, format="svg", dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_ablation_generated_spectra(
    pred_spectra: np.ndarray,
    x_axis: np.ndarray,
    out_path: Path,
    variant_name: str,
    lo: float = 9500,
    hi: float = 11000,
) -> None:
    plot_generated_spectra_with_zoom(
        pred_spectra=pred_spectra,
        x_axis=x_axis,
        out_path=out_path,
        title=f"{variant_name}: Generated Spectrum",
        lo=lo,
        hi=hi,
    )

#!/usr/bin/env python3
"""NSTAR accel-grid erosion benchmark: figure and animated GIF.

usage: plot_nstar_erosion.py RUN_DIR REFERENCE_JSON OUT_DIR [--frames N]

RUN_DIR is the output of benchmarks/nstar_erosion (rate_map.csv,
profile_AA.csv, profile_BB.csv, summary.txt). Depth(t) = rate * t, as both
NASA tests found pit and groove depths growing about linearly with time.

Writes OUT_DIR/nstar_erosion_benchmark.png and OUT_DIR/nstar_erosion.gif.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

PITCH = 2.216
LX, LY = PITCH, PITCH * np.sqrt(3.0)
R_ACCEL_FACE = 1.350 / 2          # accel hole radius at the downstream face
T_ACCEL = 510.0                   # um

# Dark theme shared with tools/live_nstar3d.py
BG, PANEL = "#151821", "#1b1e27"
INK, MUTED, GRID = "#eceef2", "#9ea6b8", "#2b2f3b"
SIM, MEAS, FFX, HOLE = "#60a5fa", "#f87171", "#c4b5fd", "#4b5163"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titleweight": "bold", "axes.titlesize": 10,
    "legend.facecolor": PANEL, "legend.edgecolor": GRID, "legend.labelcolor": INK,
})


def smooth_web(a, web):
    """3x3 mean over web cells (same definition as nstar_rehit / calibrate_nstar)."""
    out = np.zeros_like(a)
    for iy in range(a.shape[0]):
        for ix in range(a.shape[1]):
            sl = (slice(max(iy - 1, 0), iy + 2), slice(max(ix - 1, 0), ix + 2))
            w = web[sl]
            out[iy, ix] = a[sl][w].mean() if w.any() else 0.0
    return out


def load_run(d, rate_map=None):
    """Rate map (the run's own, or e.g. a yield-scaled one from nstar_rehit)
    and the B-B / A-A profiles rebuilt from it."""
    m = np.genfromtxt(rate_map or os.path.join(d, "rate_map.csv"), delimiter=",", names=True)
    xs, ys = np.unique(m["x_mm"]), np.unique(m["y_mm"])
    nx, ny = len(xs), len(ys)
    rate = m["rate_um_per_khr"].reshape(ny, nx)
    web = m["web"].reshape(ny, nx).astype(bool)
    dx = xs[1] - xs[0]
    sm = smooth_web(np.where(web, rate, 0.0), web)
    # B-B: x = Lx/2, from the centre hole (y = Ly/2) down to the groove
    # (y = 0) and back up its mirror image
    ix, iyc = int(round(LX / 2 / dx)), int(round(LY / 2 / dx))
    path = list(range(iyc, -1, -1)) + list(range(1, iyc + 1))
    bb = np.zeros(len(path), dtype=[("s_mm", float), ("rate_um_per_khr", float), ("web", float)])
    bb["s_mm"] = np.arange(len(path)) * dx
    bb["rate_um_per_khr"] = [sm[iy, ix] for iy in path]
    bb["web"] = [web[iy, ix] for iy in path]
    aa = np.zeros(nx, dtype=[("x_mm", float), ("rate_um_per_khr", float), ("web", float)])
    aa["x_mm"], aa["rate_um_per_khr"], aa["web"] = xs, sm[0, :], web[0, :]
    summary = ""
    if os.path.exists(os.path.join(d, "summary.txt")):
        with open(os.path.join(d, "summary.txt")) as f:
            summary = f.read()
    return xs, ys, rate, web, bb, aa, summary


def pit_and_groove(xs, ys, rate, web):
    """Pit = deepest point within 2 cells of the triple point, groove = value
    at the bridge centre, both on the 3x3-smoothed map."""
    dx = xs[1] - xs[0]
    sm = smooth_web(np.where(web, rate, 0.0), web)
    ixp, iyp = int(round(LX / 2 / dx)), int(round(LY / 6 / dx))
    box = (slice(max(iyp - 2, 0), iyp + 3), slice(max(ixp - 2, 0), ixp + 3))
    pit = np.where(web[box], sm[box], 0).max()
    groove = sm[0, int(round(LX / 2 / dx))]
    return pit, groove


def tiled(xs, ys, field):
    """Mirror the cell to 2x2 cells (the full hexagonal neighbourhood)."""
    f = np.concatenate([field, field[:, ::-1][:, 1:]], axis=1)
    f = np.concatenate([f, f[::-1, :][1:, :]], axis=0)
    x = np.concatenate([xs, 2 * LX - xs[::-1][1:]])
    y = np.concatenate([ys, 2 * LY - ys[::-1][1:]])
    return x, y, f


def style(ax):
    ax.tick_params(colors=MUTED, labelsize=8)
    for name, sp_ in ax.spines.items():
        sp_.set_color(GRID)
        sp_.set_visible(name in ("left", "bottom"))
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def draw_map(ax, xs, ys, rate, web, t_kh, vmax):
    x, y, d = tiled(xs, ys, np.where(web, rate * t_kh, np.nan))
    im = ax.pcolormesh(x, y, d, cmap="inferno", vmin=0, vmax=vmax, shading="auto")
    for cx in (0, LX, 2 * LX):
        for cy in (0, LY, 2 * LY):
            ax.add_patch(Circle((cx, cy), R_ACCEL_FACE, fc=BG, ec=GRID, lw=0.8))
    for cx in (LX / 2, 3 * LX / 2):
        for cy in (LY / 2, 3 * LY / 2):
            ax.add_patch(Circle((cx, cy), R_ACCEL_FACE, fc=BG, ec=GRID, lw=0.8))
    # Cut lines: B-B (x = Lx/2, centre hole to mirrored hole), A-A (y = 0)
    ax.plot([LX / 2, LX / 2], [LY / 2, LY * 1.5], color=SIM, lw=1.2, ls="--")
    ax.text(LX / 2 + 0.06, LY * 1.5 - 0.35, "B-B", color=SIM, fontsize=8)
    ax.plot([0, LX], [LY, LY], color="#0f766e", lw=1.2, ls="--")
    ax.text(0.08, LY + 0.08, "A-A", color="#0f766e", fontsize=8)
    ax.set_xlim(0, 2 * LX); ax.set_ylim(0, 2 * LY)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)", color=MUTED, fontsize=9)
    ax.set_ylabel("y (mm)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    return im


def draw_profile(ax, c, t_kh, final):
    bb, ldt, ffx = c["bb"], c["ldt"], c["ffx"]
    s = bb["s_mm"]; h = np.where(bb["web"] > 0, T_ACCEL - bb["rate_um_per_khr"] * t_kh, np.nan)
    for x0, x1 in ((0, R_ACCEL_FACE), (LY - R_ACCEL_FACE, LY)):
        ax.axvspan(x0, x1, color=HOLE, alpha=0.45, lw=0)
    ax.fill_between(s, h, T_ACCEL, where=np.isfinite(h), color=SIM, alpha=0.22, lw=0)
    ax.plot(s, h, color=SIM, lw=2.4, label=f"PYBEMCS-3D, {t_kh * 1000:,.0f} h")
    ax.axhline(T_ACCEL, color=MUTED, lw=1, ls="--", label="original surface")
    sp = LY / 2 - LY / 6      # pit positions along B-B
    if final:
        ax.plot([sp, LY - sp], [T_ACCEL * (1 - ldt["pit_fraction"])] * 2, "D", color=MEAS, ms=8, mec=BG,
                label="LDT 8,200 h, pit (measured)")
        ax.plot([LY / 2], [T_ACCEL * (1 - ldt["groove_fraction"])], "s", color=MEAS, ms=7,
                mfc=PANEL, mew=2, label="LDT 8,200 h, mid-groove (measured)")
        ax.plot([sp, LY - sp], [T_ACCEL * (1 - ffx["ldt_pit_fraction"])] * 2, "x", color=FFX, ms=8,
                mew=2, label="ffx simulation (Farnell 2007)")
        ax.plot([LY / 2], [T_ACCEL * (1 - ffx["ldt_groove_fraction"])], "x", color=FFX, ms=8, mew=2)
    ax.set_xlim(0, LY); ax.set_ylim(0, 560)
    ax.set_xlabel("distance along B-B: hole - pit - groove - pit - hole (mm)", color=MUTED, fontsize=8)
    ax.set_ylabel("height above upstream face (um)", color=MUTED, fontsize=8)
    style(ax)

def draw_history(ax, c, t_kh):
    pit, groove, T_END, elt, ldt, ffx = c["pit"], c["groove"], c["T_END"], c["elt"], c["ldt"], c["ffx"]
    t = np.linspace(0, T_END, 50)
    ax.plot(t, 100 * pit * t / T_ACCEL, color=SIM, lw=2, label="sim pit")
    ax.plot(t, 100 * groove * t / T_ACCEL, color=SIM, lw=2, ls="--", label="sim mid-groove")
    te, de = np.array(elt["time_kh"]), np.array(elt["depth_um"])
    th15 = te <= elt["th15_until_kh"]
    ax.plot(te[th15], 100 * de[th15] / T_ACCEL, "o", color=MEAS, ms=5, label="ELT pit, TH15 (measured)")
    ax.plot(te[~th15], 100 * de[~th15] / T_ACCEL, "o", color=MEAS, ms=5, mfc=PANEL,
            label="ELT pit, after throttling to TH8")
    ax.plot([ldt["time_kh"]], [100 * ldt["pit_fraction"]], "D", color=MEAS, ms=8, mec=BG,
            label="LDT 8,200 h pit / groove")
    ax.plot([ldt["time_kh"]], [100 * ldt["groove_fraction"]], "s", color=MEAS, ms=7, mfc=PANEL, mew=2)
    ax.plot(ffx["elt_time_kh"][:1], [100 * ffx["elt_pit_fraction"][0]], "x", color=FFX, ms=7, mew=2,
            label="ffx simulation (Farnell 2007)")
    ax.plot([ldt["time_kh"]], [100 * ffx["ldt_pit_fraction"]], "x", color=FFX, ms=7, mew=2)
    ax.plot([ldt["time_kh"]], [100 * ffx["ldt_groove_fraction"]], "x", color=FFX, ms=7, mew=2)
    ax.axvline(t_kh, color=MUTED, lw=1)
    ax.set_xlim(0, 11); ax.set_ylim(0, 100)
    ax.set_xlabel("run time (kh)", color=MUTED, fontsize=8)
    ax.set_ylabel("depth (% of accel thickness)", color=MUTED, fontsize=8)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("ref"); ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=70)
    ap.add_argument("--note", default="", help="footer text, e.g. the simulation wall time")
    ap.add_argument("--rate-map", default=None, help="rate map to plot (default RUN/rate_map.csv)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ref = json.load(open(a.ref))
    xs, ys, rate, web, bb, aa, summary = load_run(a.run, a.rate_map)
    pit, groove = pit_and_groove(xs, ys, rate, web)
    T_END = ref["ldt_center"]["time_kh"]
    elt = ref["elt_center_pit_depth"]
    ldt = ref["ldt_center"]
    ffx = ref["ffx_F07"]
    print(f"sim pit rate {pit:.1f} um/khr, mid-groove {groove:.1f} um/khr; "
          f"LDT measured {ldt['pit_rate_um_per_khr']} / {ldt['bridge_rate_um_per_khr']}")
    vmax = max(T_ACCEL * 0.6, np.nanmax(np.where(web, rate, np.nan)) * T_END)
    vmax = min(vmax, T_ACCEL)
    ctx = dict(bb=bb, ldt=ldt, ffx=ffx, elt=elt, pit=pit, groove=groove, T_END=T_END)
    profile = lambda ax, t_kh, final: draw_profile(ax, ctx, t_kh, final)
    history = lambda ax, t_kh: draw_history(ax, ctx, t_kh)

    # ── Static figure ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 5.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.3, 1.0], hspace=0.45, wspace=0.45)
    ax0 = fig.add_subplot(gs[:, 0]); ax1 = fig.add_subplot(gs[:, 1]); ax2 = fig.add_subplot(gs[:, 2])
    im = draw_map(ax0, xs, ys, rate, web, T_END, vmax)
    cb = fig.colorbar(im, ax=ax0, fraction=0.05, pad=0.03)
    cb.set_label("depth at 8,200 h (um)", color=MUTED, fontsize=8); cb.ax.tick_params(labelsize=7, colors=MUTED)
    ax0.set_title("Accel grid, downstream face", color=INK, fontsize=10, loc="left")
    profile(ax1, T_END, True)
    ax1.set_title("B-B profile at 8,200 h", color=INK, fontsize=10, loc="left")
    ax1.legend(fontsize=7, frameon=False, loc="lower left")
    history(ax2, T_END)
    ax2.set_title("Centre pit and groove depth", color=INK, fontsize=10, loc="left")
    ax2.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("NSTAR accelerator-grid pits and grooves, TH15 (1.76 A, -180 V)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    if a.note:
        fig.text(0.01, -0.02, a.note, color=MUTED, fontsize=8, ha="left")
    fig.savefig(os.path.join(a.out, "nstar_erosion_benchmark.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # ── Animated GIF ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(11, 4.6), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], hspace=0.5, wspace=0.25)
    axm = fig.add_subplot(gs[:, 0]); axp = fig.add_subplot(gs[0, 1]); axh = fig.add_subplot(gs[1, 1])
    n = a.frames
    times = list(np.linspace(0, T_END, n)) + [T_END] * 15

    def frame(i):
        t = times[i]
        for ax in (axm, axp, axh):
            ax.clear()
        draw_map(axm, xs, ys, rate, web, t, vmax)
        axm.set_title(f"Accel grid downstream face   {t * 1000:,.0f} h", color=INK, fontsize=10, loc="left")
        profile(axp, t, i >= n - 1)
        axp.set_title("B-B profile vs NASA 8,200 h test", color=INK, fontsize=9, loc="left")
        if i >= n - 1:
            axp.legend(fontsize=6, frameon=False, loc="lower left")
        history(axh, t)
        axh.set_title("Centre pit depth: simulation vs NSTAR ELT / LDT", color=INK, fontsize=9, loc="left")
        if a.note:
            fig.texts.clear()
            fig.text(0.01, 0.01, a.note, color=MUTED, fontsize=7, ha="left")
        return []

    ani = animation.FuncAnimation(fig, frame, frames=len(times), blit=False)
    ani.save(os.path.join(a.out, "nstar_erosion.gif"), writer=animation.PillowWriter(fps=12))
    plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

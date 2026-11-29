#!/usr/bin/env python3
"""Live dashboard for a running benchmarks/nstar_erosion job.

usage: live_progress.py RUN_DIR [--warm N]

Re-reads RUN_DIR/progress.csv every few seconds and plots beam current,
accel impingement, divergence and potentials against step. Read-only: it
never touches the simulation.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--warm", type=int, default=3000)
ap.add_argument("--total", type=int, default=9000)
a = ap.parse_args()
path = os.path.join(a.run, "progress.csv")

fig, axs = plt.subplots(2, 2, figsize=(11, 6.5))
fig.canvas.manager.set_window_title(f"nstar_erosion live: {os.path.abspath(a.run)}")


def update(_):
    try:
        d = np.genfromtxt(path, delimiter=",", names=True)
    except Exception:
        return
    if d.size < 2:
        return
    d = np.atleast_1d(d)
    s = d["step"]
    for ax in axs.flat:
        ax.clear()
        ax.grid(alpha=0.3)
        ax.axvspan(0, a.warm, color="0.92", zorder=0)
        ax.set_xlim(0, a.total)
    ax = axs[0, 0]
    ax.plot(s, d["I_beam_mA"] / 2, color="#2563eb")
    ax.axhline(0.233, color="#dc2626", ls="--", lw=1)
    ax.text(50, 0.236, "target 0.233 mA (Farnell)", color="#dc2626", fontsize=8)
    ax.set_title("beamlet current per hole (mA)", fontsize=10, loc="left")
    ax = axs[0, 1]
    ax.plot(s, 100 * d["I_accel_mA"] / np.maximum(d["I_beam_mA"], 1e-9), ".", color="#7c3aed", ms=4)
    w = s > a.warm
    if w.sum() > 0:
        avg = 100 * d["I_accel_mA"][w].mean() / max(d["I_beam_mA"][w].mean(), 1e-9)
        ax.axhline(avg, color="#7c3aed", lw=1)
        ax.text(a.warm + 50, avg * 1.05 + 0.01, f"running mean {avg:.3f}%", color="#7c3aed", fontsize=8)
    ax.set_title("accel impingement (% of beam)", fontsize=10, loc="left")
    ax = axs[1, 0]
    ax.plot(s, d["div95_deg"], color="#0f766e")
    ax.set_title("95% divergence (deg)", fontsize=10, loc="left")
    ax.set_xlabel("step  (grey = warm-up)")
    ax = axs[1, 1]
    ax.plot(s, d["min_axis_V"], color="#ea580c", label="min axis potential")
    if "plume_V" in d.dtype.names:
        ax.plot(s, d["plume_V"], color="#475569", label="plume potential")
    ax.legend(fontsize=8)
    ax.set_title("potentials (V)", fontsize=10, loc="left")
    ax.set_xlabel("step")
    fig.suptitle(f"NSTAR erosion run: step {int(s[-1])} / {a.total}", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()


ani = FuncAnimation(fig, update, interval=5000, cache_frame_data=False)
update(0)
plt.show()

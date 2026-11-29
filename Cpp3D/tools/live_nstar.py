#!/usr/bin/env python3
"""Live view of a running benchmarks/nstar_erosion job (started with --snap N).

usage: live_nstar.py RUN_DIR

Panels, refreshed every few seconds from RUN_DIR/snap.bin and progress.csv:
  - side view (x-z plane through the centre hole): potential, electrodes,
    beam ions (blue) and CEX ions (orange) near that plane, with fading
    trails from the previous snapshots
  - accel-grid downstream-face erosion: depth accumulated since the end of
    the warm-up, as a rate in um/khr (mirrored to the hexagonal neighbourhood)
  - beam and accel currents vs step
Read-only: it never touches the simulation.
"""
import os
import sys
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

run = sys.argv[1]
snap_path = os.path.join(run, "snap.bin")
prog_path = os.path.join(run, "progress.csv")
trails = deque(maxlen=6)
state = {"step": -1}


def read_snap():
    with open(snap_path, "rb") as f:
        b = f.read()
    o = 0
    def take(dtype, n):
        nonlocal o
        a = np.frombuffer(b, dtype=dtype, count=n, offset=o)
        o += a.nbytes
        return a
    ver, step, nx, ny, nz = take(np.int32, 5)
    dx, Lx, Ly, Lz, za0, za1, zs0, ts = take(np.float64, 8)
    warm, total = take(np.int32, 2)
    V = take(np.float32, nz * nx).reshape(nz, nx)
    S = take(np.uint8, nz * nx).reshape(nz, nx)
    D = take(np.float32, ny * nx).reshape(ny, nx)
    npart = take(np.int32, 1)[0]
    P = take(np.float32, npart * 5).reshape(npart, 5)
    tavg = take(np.float64, 1)[0]
    return dict(step=int(step), nx=nx, ny=ny, nz=nz, dx=dx, Lx=Lx, Ly=Ly, Lz=Lz, za0=za0,
                za1=za1, warm=int(warm), total=int(total), V=V, S=S, D=D, P=P, tavg=tavg)


fig = plt.figure(figsize=(14, 7.5))
fig.canvas.manager.set_window_title(f"PYBEMCS-3D live: NSTAR erosion ({os.path.abspath(run)})")
gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], height_ratios=[1.4, 1], hspace=0.35, wspace=0.2)
ax_side = fig.add_subplot(gs[:, 0])
ax_dmg = fig.add_subplot(gs[0, 1])
ax_cur = fig.add_subplot(gs[1, 1])
ax_acc = ax_cur.twinx()
cbar = {"side": None, "dmg": None}


def update(_):
    try:
        s = read_snap()
    except Exception:
        return
    if s["step"] != state["step"]:
        state["step"] = s["step"]
        P = s["P"]
        near = np.abs(P[:, 1] - s["Ly"] / 2) < 0.35          # ions near the slice plane
        trails.append(P[near])
    ext = [0, s["Lz"], 0, s["Lx"]]

    # Side view: z horizontal (beam to the right), x vertical
    ax_side.clear()
    Vm = np.ma.masked_where(s["S"] > 0, s["V"])
    im = ax_side.imshow(Vm.T, origin="lower", extent=ext, cmap="viridis", aspect="auto",
                        vmin=-200, vmax=1150)
    ax_side.imshow(np.ma.masked_where(s["S"].T == 0, s["S"].T), origin="lower", extent=ext,
                   cmap="Greys", vmin=0, vmax=1.6, aspect="auto")
    for k, tr in enumerate(trails):
        a = 0.08 + 0.12 * k
        last = k == len(trails) - 1
        beam, cex = tr[tr[:, 4] < 0.5], tr[tr[:, 4] > 0.5]
        ax_side.scatter(beam[:, 2], beam[:, 0], s=0.6, c="#93c5fd" if not last else "#1d4ed8",
                        alpha=a if not last else 0.6, lw=0)
        ax_side.scatter(cex[:, 2], cex[:, 0], s=6 if last else 3, c="#f97316",
                        alpha=min(1, 2 * a) if not last else 0.95, lw=0)
    ax_side.set_xlim(0, s["Lz"]); ax_side.set_ylim(0, s["Lx"])
    ax_side.set_xlabel("z (mm)  - beam direction ->"); ax_side.set_ylabel("x (mm)")
    ax_side.set_title("Potential, electrodes and ions near the centre-hole plane   "
                      "(blue = beam, orange = CEX, faded = trail)", fontsize=10, loc="left")
    if cbar["side"] is None:
        cbar["side"] = fig.colorbar(im, ax=ax_side, fraction=0.03, pad=0.01, label="V")

    # Damage map (rate since the end of the warm-up), mirrored 2x2
    ax_dmg.clear()
    D = s["D"]
    if s["tavg"] > 0:
        F = D / s["tavg"] * 3.6e6                       # um over tavg seconds -> um/khr
        label = "erosion rate (um/khr)"
    else:
        F = D; label = "warm-up: damage reset at step %d" % s["warm"]
    F = np.concatenate([F, F[:, ::-1][:, 1:]], axis=1)
    F = np.concatenate([F, F[::-1, :][1:, :]], axis=0)
    pos = F[F > 0]
    vmax = np.percentile(pos, 99) if pos.size > 10 else 1.0
    imd = ax_dmg.imshow(F, origin="lower", extent=[0, 2 * s["Lx"], 0, 2 * s["Ly"]], cmap="magma_r",
                        vmin=0, vmax=vmax)
    for cx in (0, s["Lx"], 2 * s["Lx"]):
        for cy in (0, s["Ly"], 2 * s["Ly"]):
            ax_dmg.add_patch(Circle((cx, cy), 0.675, fc="white", ec="0.8", lw=0.6))
    for cx in (s["Lx"] / 2, 1.5 * s["Lx"]):
        for cy in (s["Ly"] / 2, 1.5 * s["Ly"]):
            ax_dmg.add_patch(Circle((cx, cy), 0.675, fc="white", ec="0.8", lw=0.6))
    ax_dmg.set_title(f"Accel grid downstream face: {label}", fontsize=9, loc="left")
    ax_dmg.set_xticks([]); ax_dmg.set_yticks([])
    if cbar["dmg"] is not None:
        cbar["dmg"].remove()
    cbar["dmg"] = fig.colorbar(imd, ax=ax_dmg, fraction=0.04, pad=0.02)

    # Currents
    ax_cur.clear()
    ax_acc.clear()
    try:
        d = np.atleast_1d(np.genfromtxt(prog_path, delimiter=",", names=True))
        if d.size > 1:
            ax_cur.plot(d["step"], d["I_beam_mA"] / 2, color="#2563eb", label="beamlet / hole (mA)")
            ax_cur.axhline(0.233, color="#dc2626", ls="--", lw=1, label="target 0.233 mA")
            ax_acc.plot(d["step"], 1e3 * d["I_accel_mA"], ".", color="#7c3aed", ms=3)
            ax_acc.set_ylabel("accel impingement (uA)", color="#7c3aed", fontsize=8)
            ax_acc.tick_params(labelsize=7, colors="#7c3aed")
    except Exception:
        pass
    ax_cur.axvspan(0, s["warm"], color="0.93", zorder=0)
    ax_cur.set_xlim(0, s["total"])
    ax_cur.legend(fontsize=7, loc="lower right")
    ax_cur.set_xlabel("step (grey = warm-up)", fontsize=8)
    ax_cur.tick_params(labelsize=7)
    fig.suptitle(f"NSTAR TH15 erosion run: step {s['step']} / {s['total']}", fontsize=12,
                 x=0.01, ha="left")


ani = FuncAnimation(fig, update, interval=3000, cache_frame_data=False)
update(0)
plt.show()

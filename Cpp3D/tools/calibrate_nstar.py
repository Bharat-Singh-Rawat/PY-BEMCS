#!/usr/bin/env python3
"""Calibrate the NSTAR erosion benchmark against the 8,200 h LDT (centre hole).

usage: calibrate_nstar.py RUN_DIR [YIELD ANGULAR]   (default eckstein wei)

Needs the per-origin output of
    nstar_rehit RUN_DIR YIELD ANGULAR --origins
from a run of benchmarks/nstar_erosion with the far-plume source on.

The CEX ions are <1% of the ions, so they barely change the fields: each
CEX population's erosion and impact current scale linearly with its source
strength. With g = gap/aperture neutral-density scale, f = far-plume source
scale and y = sputter-yield scale (downstream density fixed at 7.5e17):

    rate map  = y (M_beam + g M_gap + M_down + f M_far)
    I_accel   =    I_beam + g I_gap + I_down + f I_far      (yield-independent)
    wall loss = y (W_beam + g W_gap + W_down + f W_far)

Targets (LDT centre aperture, TH15; Polk 1997/1999, Farnell 2007):
    pit rate 25.5 um/khr, bridge (mid-groove) 5.4 um/khr,
    minimum-diameter growth 19% of 1.14 mm in 8.2 kh -> 13.2 um/khr radial,
    accel impingement 0.28% of the beamlet current (Farnell, centre hole).
Best fit by a grid search on the sum of squared log errors / relative 1-sigma.
"""
import os
import sys

import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
run = args[0]
ym, am = (args[1], args[2]) if len(args) > 2 else ("eckstein", "wei")
# --gmin X: lower bound on the gap density scale. The gap is fed by neutrals
# flowing out of the discharge, so it must be denser than the plume
# (7.5e17); --gmin 0.17 keeps it >= 2x the downstream density.
GMIN = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--gmin=")), 0.03)

PITCH = 2.216
LX, LY = PITCH, PITCH * np.sqrt(3)
N_MO = 10280.0 / 95.95e-3 * 6.02214076e23          # atoms/m^3
# Aperture wall area per hole: double cone, r 0.573 (cusp) -> 0.675 mm, 0.510 mm thick
SLANT = np.hypot(0.255, 0.675 - 0.573)
WALL_AREA_M2 = 2 * np.pi * (0.573 + 0.675) * SLANT * 1e-6

TARGETS = {  # name: (value, relative 1-sigma)
    "pit_um_per_khr": (25.5, 0.15),
    "groove_um_per_khr": (5.4, 0.20),
    "wall_um_per_khr": (13.2, 0.30),
    "impingement_pct": (0.28, 0.30),
}

# ── Load per-origin maps and totals ──────────────────────────────────────
maps, xs, ys, web = [], None, None, None
for o in range(4):
    m = np.genfromtxt(os.path.join(run, f"rate_map_{ym}_{am}_o{o}.csv"), delimiter=",", names=True)
    if xs is None:
        xs, ys = np.unique(m["x_mm"]), np.unique(m["y_mm"])
        web = m["web"].reshape(len(ys), len(xs)).astype(bool)
    maps.append(m["rate_um_per_khr"].reshape(len(ys), len(xs)))
tot = np.loadtxt(os.path.join(run, f"origins_{ym}_{am}.txt"), skiprows=1)
I_o, face_o, wall_o = tot[:, 1], tot[:, 2], tot[:, 3]
with open(os.path.join(run, "summary.txt")) as f:
    beam = [l for l in f if l.startswith("beam current per cell")][0]
I_beam = float(beam.split()[4]) * 1e-3                 # A per cell
dx = xs[1] - xs[0]


def smooth(a):
    """3x3 mean over web cells (same as nstar_rehit)."""
    out = np.zeros_like(a)
    for iy in range(a.shape[0]):
        for ix in range(a.shape[1]):
            sl = (slice(max(iy - 1, 0), iy + 2), slice(max(ix - 1, 0), ix + 2))
            w = web[sl]
            out[iy, ix] = a[sl][w].mean() if w.any() else 0.0
    return out


S = [smooth(m) for m in maps]
ixp, iyp = int(round(LX / 2 / dx)), int(round(LY / 6 / dx))
ixg = int(round(LX / 2 / dx))
box = (slice(max(iyp - 2, 0), iyp + 3), slice(max(ixp - 2, 0), ixp + 3))


S_box = np.stack([np.where(web[box], s[box], 0.0) for s in S])   # (4, 5, 5)
S_grv = np.array([s[0, ixg] for s in S])


def metrics(g, f, y):
    k = np.array([1.0, g, 1.0, f])
    pit = y * np.tensordot(k, S_box, axes=1).max()
    groove = y * (k @ S_grv)
    wall_atoms_per_hole = y * (k @ wall_o) / 2.0      # cell holds two holes
    wall = wall_atoms_per_hole / N_MO / WALL_AREA_M2 * 1e6 * 3.6e6
    imp = 100 * (k @ I_o) / I_beam
    return {"pit_um_per_khr": pit, "groove_um_per_khr": groove,
            "wall_um_per_khr": wall, "impingement_pct": imp}


def cost(mt):
    return sum((np.log(mt[k] / v) / s) ** 2 for k, (v, s) in TARGETS.items())


print(f"run {run}, yield {ym}/{am}; beam {I_beam * 1e3:.4f} mA per cell")
print("per-origin impact current [% of beam]:", np.round(100 * I_o / I_beam, 4), "(beam, gap, down, far)")
m0 = metrics(1, 1, 1)
print("as run (g = f = y = 1):", {k: round(v, 3) for k, v in m0.items()})

best = (np.inf, None)
G = np.geomspace(GMIN, 3, 70)
F = np.concatenate([[0.0], np.geomspace(0.005, 3, 70)])
Y = np.geomspace(0.2, 2.0, 45)
for g in G:
    for f in F:
        for y in Y:
            mt = metrics(g, f, y)
            c = cost(mt)
            if c < best[0]:
                best = (c, (g, f, y), mt)
c, (g, f, y), mt = best
print(f"\nbest fit (g >= {GMIN}): g = {g:.3f} (gap density {g * 9e18:.2e} m^-3), f = {f:.3f} "
      f"(far-plume L = {f * 24:.1f} mm), y = {y:.3f} (yield x{y:.2f}); chi2 = {c:.2f}")
for k, (v, s) in TARGETS.items():
    print(f"  {k:20s} model {mt[k]:8.3f}   target {v:7.3f} +-{100 * s:.0f}%   "
          f"({100 * (mt[k] / v - 1):+.0f}%)")
print(f"  pit/groove           model {mt['pit_um_per_khr'] / mt['groove_um_per_khr']:.2f}   "
      f"target {25.5 / 5.4:.2f}")
np.save(os.path.join(run, "calibration.npy"), np.array([g, f, y, c]))

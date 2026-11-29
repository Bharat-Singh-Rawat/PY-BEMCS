"""Plot simulated divergence vs perveance against Aston (1977) data.
usage: python3 plot_perveance.py sim.csv [sim2.csv ...] -o out.png"""
import sys, csv, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("sim", nargs="+"); ap.add_argument("-o", default="divergence_vs_perveance.png")
ap.add_argument("--label", default="PY-BEMCS 3D (Xe)")
a = ap.parse_args()

def rows(fn):
    with open(fn) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))

ref = rows(__file__.replace("plot_perveance.py", "aston1977_divergence.csv"))
sim = sorted((r for fn in a.sim for r in rows(fn)), key=lambda r: float(r["NPPH_ArEq_nA"]))

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
styles = {"32": ("#9aa5b1", "v"), "40": ("#1f4e9c", "o"), "50": ("#9aa5b1", "^")}
for vd, (c, m) in styles.items():
    pts = [r for r in ref if r["gas"] == "Xe" and r["VD_V"] == vd]
    x = [float(r["NPPH_ArEq_nA"]) for r in pts]; y = [float(r["alpha_deg"]) for r in pts]
    ax.plot(x, y, m + "-", color=c, ms=5, lw=1.2 if vd == "40" else 0.8,
            label=f"Aston 1977, Xe, V_D = {vd} V" + (" (±1° accuracy)" if vd == "40" else ""))
    if vd == "40":
        ax.fill_between(x, np.array(y) - 1, np.array(y) + 1, color=c, alpha=0.10, lw=0)
# Split at the maximum extracted current: points at higher plasma density
# but lower current lie past the perveance limit (over-dense meniscus).
byn = sorted(sim, key=lambda r: float(r["n0"]))
imax = max(range(len(byn)), key=lambda i: float(byn[i]["I_hole_uA"]))
main = sorted(byn[:imax + 1], key=lambda r: float(r["NPPH_ArEq_nA"]))
over = byn[imax:]
xs = [float(r["NPPH_ArEq_nA"]) for r in main]; ys = [float(r["alpha95_deg"]) for r in main]
ax.plot(xs, ys, "s-", color="#d1495b", ms=6, lw=1.8, label=a.label + ", V_D = 40 V")
if len(over) > 1:
    xo = [float(r["NPPH_ArEq_nA"]) for r in over]; yo = [float(r["alpha95_deg"]) for r in over]
    ax.plot(xo, yo, "s--", color="#d1495b", ms=6, mfc="white", lw=1.0,
            label="PY-BEMCS 3D, plasma density above the perveance limit")
ax.set_xlabel("Normalized perveance per hole, argon-equivalent  (nA / V$^{1.5}$)")
ax.set_ylabel("Divergence half-angle, 95% of current  (deg)")
ax.set_title("Two-grid beamlet divergence: d$_s$ = 2.06 mm, l$_g$/d$_s$ = 0.494, V$_T$ = 1100 V, R = 0.7", fontsize=9.5)
ax.set_xlim(0, 4.2); ax.set_ylim(0, 25); ax.grid(alpha=0.25)
ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(a.o)
print("wrote", a.o)

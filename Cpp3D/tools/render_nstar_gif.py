#!/usr/bin/env python3
"""Landing-page GIF for the NSTAR erosion benchmark: the accel grid rendered
in 3D with its downstream face carved by the eroded depth, next to the B-B
profile and the pit-depth history against the NASA data.

usage: render_nstar_gif.py RUN_DIR REFERENCE_JSON OUT.gif [--frames N] [--note TEXT]
                           [--rate-map FILE]

Depth(t) = rate * t (true scale, no exaggeration), with the rate map from
benchmarks/nstar_erosion (or --rate-map, e.g. one from nstar_rehit).
"""
import argparse
import json
import os
import sys

import numpy as np
import vtk
from vtk.util import numpy_support as ns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_nstar_erosion as pn   # shared theme, panels and loaders

RS_IN, RS_OUT = 1.910 / 2, 2.063 / 2
RA_IN, RA_OUT = 1.146 / 2, 1.350 / 2
TS, GAP, TA, UP = 0.381, 0.306, 0.510, 1.0
ZS0 = UP
ZA0 = UP + TS + GAP
ZA1 = ZA0 + TA


class GridRenderer:
    """Offscreen VTK render of the screen + accel grids on 2x2 lattice cells."""

    def __init__(self, xs, ys, size=(900, 680)):
        self.h = xs[1] - xs[0]
        h, Lx, Ly = self.h, pn.LX, pn.LY
        self.vx = np.arange(-h, 2 * Lx + 2 * h, h)
        self.vy = np.arange(-h, 2 * Ly + 2 * h, h)
        self.vz = np.arange(ZS0 - 2 * h, ZA1 + 3 * h, h)
        X, Y = np.meshgrid(self.vx, self.vy, indexing="xy")
        centres = [(i * Lx, j * Ly) for i in range(3) for j in range(3)] + \
                  [((i + 0.5) * Lx, (j + 0.5) * Ly) for i in range(2) for j in range(2)]
        self.dmin = np.full(X.shape, 1e9)
        for cx, cy in centres:
            self.dmin = np.minimum(self.dmin, np.hypot(X - cx, Y - cy))
        self.X, self.Y = X, Y

        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.08, 0.09, 0.12); self.ren.SetBackground2(0.17, 0.19, 0.24)
        self.ren.GradientBackgroundOn()
        self.win = vtk.vtkRenderWindow(); self.win.SetOffScreenRendering(1)
        self.win.AddRenderer(self.ren); self.win.SetSize(*size); self.win.SetMultiSamples(8)
        self.actor = vtk.vtkActor(); self.mapper = vtk.vtkPolyDataMapper()
        self.actor.SetMapper(self.mapper)
        p = self.actor.GetProperty()
        p.SetDiffuse(0.8); p.SetSpecular(0.35); p.SetSpecularPower(30); p.SetAmbient(0.12)
        self.ren.AddActor(self.actor)
        self.hf_mapper = vtk.vtkPolyDataMapper()
        self.hf_actor = vtk.vtkActor(); self.hf_actor.SetMapper(self.hf_mapper)
        hp = self.hf_actor.GetProperty(); hp.SetAmbient(0.35); hp.SetDiffuse(0.7); hp.SetSpecular(0.15)
        self.ren.AddActor(self.hf_actor)
        lk = vtk.vtkLightKit(); lk.SetKeyLightIntensity(0.65); lk.AddLightsToRenderer(self.ren)
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(Lx, Ly, ZA1 - 0.3)
        cam.SetPosition(Lx + 2.2, Ly - 3.6, ZA1 + 6.2)     # downstream, looking at the accel face
        cam.SetViewUp(0, 1, 0); cam.SetViewAngle(34)

    def lut(self, vmax):
        cmap = matplotlib.colormaps["inferno"]
        lut = vtk.vtkLookupTable(); lut.SetNumberOfTableValues(256); lut.SetRange(0, vmax)
        for i in range(256):
            if i < 4:
                lut.SetTableValue(i, 0.58, 0.60, 0.64, 1.0)     # uneroded metal
            else:
                r, g, b, _ = cmap(0.15 + 0.85 * i / 255)
                lut.SetTableValue(i, r, g, b, 1.0)
        lut.Build()
        return lut

    def render(self, depth_cell_um, vmax):
        """depth_cell_um: (ny, nx) depth on the lattice cell; mirrored 2x2."""
        f = np.concatenate([depth_cell_um, depth_cell_um[:, ::-1][:, 1:]], axis=1)
        f = np.concatenate([f, f[::-1, :][1:, :]], axis=0)
        # Pad to the voxel grid (one cell margin on the low side)
        Dv = np.zeros(self.X.shape)
        ny, nx = f.shape
        Dv[1:1 + ny, 1:1 + nx] = f[:Dv.shape[0] - 1, :Dv.shape[1] - 1]
        Dmm = Dv * 1e-3
        h = self.h
        vol = np.zeros((len(self.vz), len(self.vy), len(self.vx)), dtype=np.float32)
        for k, z in enumerate(self.vz):
            if ZS0 <= z <= ZS0 + TS:
                r = RS_IN + (RS_OUT - RS_IN) * abs(z - (ZS0 + TS / 2)) / (TS / 2)
                vol[k] = np.clip((self.dmin - r) / h + 0.5, 0, 1)
            elif ZA0 <= z <= ZA1 + h:
                r = RA_IN + (RA_OUT - RA_IN) * abs(min(z, ZA1) - (ZA0 + TA / 2)) / (TA / 2)
                fxy = np.clip((self.dmin - r) / h + 0.5, 0, 1)
                fz = np.clip((ZA1 - Dmm - z) / h + 0.5, 0, 1)       # carved downstream face
                vol[k] = np.minimum(fxy, fz)
        img = vtk.vtkImageData()
        img.SetDimensions(len(self.vx), len(self.vy), len(self.vz))
        img.SetSpacing(h, h, h); img.SetOrigin(self.vx[0], self.vy[0], self.vz[0])
        img.GetPointData().SetScalars(ns.numpy_to_vtk(vol.ravel(), deep=True))
        fe = vtk.vtkFlyingEdges3D(); fe.SetInputData(img); fe.SetValue(0, 0.5)
        sm = vtk.vtkWindowedSincPolyDataFilter(); sm.SetInputConnection(fe.GetOutputPort())
        sm.SetNumberOfIterations(12); sm.SetPassBand(0.12); sm.NormalizeCoordinatesOn()
        nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(sm.GetOutputPort()); nm.Update()
        poly = nm.GetOutput()
        # Grids in plain metal; the eroded face is drawn as a separate
        # colour-mapped height field z = face - depth (as in the live viewer)
        self.mapper.SetInputData(poly)
        self.mapper.ScalarVisibilityOff()
        self.actor.GetProperty().SetColor(0.56, 0.58, 0.62)
        keep = self.dmin > RA_OUT + 0.5 * h
        q = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]
        jj, ii = np.nonzero(q)
        nxv = len(self.vx)
        idx = lambda j, i: j * nxv + i
        quads = np.stack([np.full(ii.size, 4), idx(jj, ii), idx(jj, ii + 1), idx(jj + 1, ii + 1),
                          idx(jj + 1, ii)], axis=1).astype(np.int64).ravel()
        Z = ZA1 + 0.004 - Dmm
        pts = np.stack([self.X.ravel(), self.Y.ravel(), Z.ravel()], axis=1).astype(np.float32)
        vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(pts, deep=True))
        ca = vtk.vtkCellArray(); ca.SetCells(ii.size, ns.numpy_to_vtkIdTypeArray(quads, deep=True))
        hf = vtk.vtkPolyData(); hf.SetPoints(vp); hf.SetPolys(ca)
        hf.GetPointData().SetScalars(ns.numpy_to_vtk(Dv.ravel().astype(np.float32), deep=True))
        nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(hf); nrm.Update()
        self.hf_mapper.SetInputData(nrm.GetOutput())
        self.hf_mapper.SetLookupTable(self.lut(vmax)); self.hf_mapper.SetScalarRange(0, vmax)
        self.hf_mapper.ScalarVisibilityOn()
        self.ren.ResetCameraClippingRange()
        self.win.Render()
        w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(self.win); w2i.ReadFrontBufferOff(); w2i.Update()
        im = w2i.GetOutput()
        nxp, nyp, _ = im.GetDimensions()
        a = ns.vtk_to_numpy(im.GetPointData().GetScalars()).reshape(nyp, nxp, -1)[::-1, :, :3]
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("ref"); ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--note", default="")
    ap.add_argument("--rate-map", default=None)
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    xs, ys, rate, web, bb, aa, summary = pn.load_run(a.run, a.rate_map)
    rate = np.where(web, rate, 0.0)
    pit, groove = pn.pit_and_groove(xs, ys, rate, web)
    # Render the 3x3-smoothed map (the one the pit/groove numbers come from)
    rate = np.where(web, pn.smooth_web(rate, web), 0.0)
    T_END = ref["ldt_center"]["time_kh"]
    ctx = dict(bb=bb, ldt=ref["ldt_center"], ffx=ref["ffx_F07"], elt=ref["elt_center_pit_depth"],
               pit=pit, groove=groove, T_END=T_END)
    vmax = max(1.0, pit * T_END)          # top of the colour scale = pit depth at 8,200 h

    gr = GridRenderer(xs, ys)
    times = list(np.linspace(0, T_END, a.frames)) + [T_END] * 12
    frames = []
    cache = {}
    for i, t in enumerate(times):
        key = round(t, 6)
        if key not in cache:
            cache[key] = gr.render(rate * t, vmax)
        img3d = cache[key]
        fig = plt.figure(figsize=(13.2, 5.4), dpi=80)
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.55, wspace=0.18,
                              left=0.01, right=0.98, top=0.88, bottom=0.11)
        ax3 = fig.add_subplot(gs[:, 0]); axp = fig.add_subplot(gs[0, 1]); axh = fig.add_subplot(gs[1, 1])
        ax3.imshow(img3d); ax3.set_axis_off()
        # Depth colour bar matching the VTK lookup table (grey = uneroded)
        cax = ax3.inset_axes([0.93, 0.18, 0.025, 0.6])
        grad = np.linspace(0, 1, 256)[:, None]
        cmap = matplotlib.colormaps["inferno"]
        cols = np.array([(0.58, 0.60, 0.64) if k < 4 else cmap(0.15 + 0.85 * k / 255)[:3] for k in range(256)])
        cax.imshow(cols[::-1, None, :], aspect="auto", extent=[0, 1, 0, vmax])
        cax.set_xticks([]); cax.yaxis.tick_right(); cax.tick_params(labelsize=7, colors=pn.MUTED)
        cax.set_title("depth\n(um)", fontsize=7, color=pn.MUTED)
        ax3.set_title(f"Accel grid, downstream face   {t * 1000:,.0f} h", loc="left")
        final = i >= a.frames - 1
        pn.draw_profile(axp, ctx, t, final)
        axp.set_title("B-B profile vs NASA 8,200 h test", loc="left")
        if final:
            axp.legend(fontsize=6.5, frameon=True, loc="lower left")
        pn.draw_history(axh, ctx, t)
        axh.set_title("Centre pit and groove depth", loc="left")
        if final:
            axh.legend(fontsize=6.5, frameon=True, loc="upper left")
        fig.suptitle("PYBEMCS-3D: NSTAR accelerator-grid pits and grooves (TH15, 1.76 A, -180 V)",
                     x=0.01, ha="left", fontsize=12, color=pn.INK, fontweight="bold")
        if a.note:
            fig.text(0.01, 0.015, a.note, fontsize=8, color=pn.MUTED)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
        plt.close(fig)
        print(f"frame {i + 1}/{len(times)}", end="\r", flush=True)
    pal = frames[-1].convert("P", palette=Image.ADAPTIVE, colors=256)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(a.out, save_all=True, append_images=q[1:], duration=[90] * (len(q) - 1) + [2500], loop=0,
              optimize=True)
    print(f"\nwrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {len(q)} frames)")


if __name__ == "__main__":
    main()

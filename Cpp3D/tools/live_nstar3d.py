#!/usr/bin/env python3
"""Interactive 3D live view of a running benchmarks/nstar_erosion job.

usage: live_nstar3d.py RUN_DIR

Reads RUN_DIR/snap.bin (written with --snap N) every few seconds and shows,
in an interactive VTK window (drag = rotate, scroll = zoom, shift-drag = pan):
  - the screen and accel grids (NSTAR geometry, mirrored to 2x2 cells of the
    hexagonal lattice), cut away through the centre holes
  - beam ions (blue) and CEX ions (orange) in 3D, with fading trails
  - the erosion rate accumulated since the warm-up, painted on the accel
    grid's downstream face
Read-only: it never touches the simulation. Keys: r = reset camera, q = quit.
"""
import os
import sys
from collections import deque

import numpy as np
import vtk
from vtk.util import numpy_support as ns

RUN = sys.argv[1]
SHOT = sys.argv[sys.argv.index("--shot") + 1] if "--shot" in sys.argv else None
# Sputter-yield scale applied to the display (e.g. 0.513 from calibrate_nstar)
YSCALE = float(sys.argv[sys.argv.index("--yscale") + 1]) if "--yscale" in sys.argv else 1.0
SNAP = os.path.join(RUN, "snap.bin")

# NSTAR geometry (must match benchmarks/nstar_erosion.cpp)
RS_IN, RS_OUT = 1.910 / 2, 2.063 / 2
RA_IN, RA_OUT = 1.146 / 2, 1.350 / 2


def read_snap():
    with open(SNAP, "rb") as f:
        b = f.read()
    o = 0
    def take(dtype, n):
        nonlocal o
        a = np.frombuffer(b, dtype=dtype, count=n, offset=o)
        o += a.nbytes
        return a
    _, step, nx, ny, nz = take(np.int32, 5)
    dx, Lx, Ly, Lz, za0, za1, zs0, ts = take(np.float64, 8)
    warm, total = take(np.int32, 2)
    take(np.float32, nz * nx); take(np.uint8, nz * nx)        # 2D slice (unused here)
    D = take(np.float32, ny * nx).reshape(ny, nx)
    npart = take(np.int32, 1)[0]
    P = take(np.float32, npart * 5).reshape(npart, 5)
    tavg = take(np.float64, 1)[0]
    return dict(step=int(step), nx=int(nx), ny=int(ny), dx=dx, Lx=Lx, Ly=Ly, Lz=Lz,
                za0=za0, za1=za1, zs0=zs0, ts=ts, warm=int(warm), total=int(total), D=D, P=P, tavg=tavg)


def mirror2(a):
    """Mirror a (ny, nx) cell field to 2x2 cells."""
    a = np.concatenate([a, a[:, ::-1][:, 1:]], axis=1)
    return np.concatenate([a, a[::-1, :][1:, :]], axis=0)


def mirror_points(P, Lx, Ly):
    x, y = P[:, 0], P[:, 1]
    imgs = []
    for mx in (False, True):
        for my in (False, True):
            Q = P.copy()
            if mx: Q[:, 0] = 2 * Lx - x
            if my: Q[:, 1] = 2 * Ly - y
            imgs.append(Q)
    return np.concatenate(imgs)


def grid_surfaces(s):
    """Contour surfaces of the screen and accel grids on 2x2 cells."""
    dx, Lx, Ly = s["dx"], s["Lx"], s["Ly"]
    zs0, ts, za0, za1 = s["zs0"], s["ts"], s["za0"], s["za1"]
    ta = za1 - za0
    h = dx
    xs = np.arange(-h, 2 * Lx + 2 * h, h)
    ys = np.arange(-h, 2 * Ly + 2 * h, h)
    zs = np.arange(zs0 - 2 * h, za1 + 3 * h, h)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    centres = [(i * Lx, j * Ly) for i in range(3) for j in range(3)] + \
              [((i + 0.5) * Lx, (j + 0.5) * Ly) for i in range(2) for j in range(2)]
    dmin = np.full(X.shape, 1e9)
    for cx, cy in centres:
        dmin = np.minimum(dmin, np.hypot(X - cx, Y - cy))
    vol = np.zeros((len(zs), len(ys), len(xs)), dtype=np.float32)
    for k, z in enumerate(zs):
        if zs0 <= z <= zs0 + ts:
            r = RS_IN + (RS_OUT - RS_IN) * abs(z - (zs0 + ts / 2)) / (ts / 2)
            vol[k] = np.clip((dmin - r) / h + 0.5, 0, 1)
        elif za0 <= z <= za1:
            r = RA_IN + (RA_OUT - RA_IN) * abs(z - (za0 + ta / 2)) / (ta / 2)
            vol[k] = np.clip((dmin - r) / h + 0.5, 0, 1)
    img = vtk.vtkImageData()
    img.SetDimensions(len(xs), len(ys), len(zs))
    img.SetSpacing(h, h, h)
    img.SetOrigin(xs[0], ys[0], zs[0])
    img.GetPointData().SetScalars(ns.numpy_to_vtk(vol.ravel(), deep=True))
    fe = vtk.vtkFlyingEdges3D(); fe.SetInputData(img); fe.SetValue(0, 0.5)
    sm = vtk.vtkWindowedSincPolyDataFilter(); sm.SetInputConnection(fe.GetOutputPort())
    sm.SetNumberOfIterations(15); sm.SetPassBand(0.1); sm.NormalizeCoordinatesOn()
    nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(sm.GetOutputPort())
    # Cut away the near half through the centre holes (keep y >= Ly)
    plane = vtk.vtkPlane(); plane.SetOrigin(0, Ly, 0); plane.SetNormal(0, 1, 0)
    clip = vtk.vtkClipPolyData(); clip.SetInputConnection(nm.GetOutputPort()); clip.SetClipFunction(plane)
    clip.Update()
    return clip.GetOutput()


ren = vtk.vtkRenderer()
ren.SetViewport(0.0, 0.0, 1.0, 1.0)
ren.SetBackground(0.08, 0.09, 0.12); ren.SetBackground2(0.20, 0.22, 0.28); ren.GradientBackgroundOn()
win = vtk.vtkRenderWindow(); win.AddRenderer(ren); win.SetSize(1400, 850)
win.SetWindowName(f"PYBEMCS-3D live 3D: NSTAR erosion ({os.path.abspath(RUN)})")
win.SetMultiSamples(8)
if SHOT:
    win.SetOffScreenRendering(1)
iren = vtk.vtkRenderWindowInteractor(); iren.SetRenderWindow(win)
iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

import time
while True:                      # wait for the run's first snapshot
    try:
        s0 = read_snap()
        break
    except Exception:
        print(f"waiting for {SNAP} ...", flush=True)
        time.sleep(3)
Lx, Ly = s0["Lx"], s0["Ly"]

gm = vtk.vtkPolyDataMapper(); gm.SetInputData(grid_surfaces(s0)); gm.ScalarVisibilityOff()
grids = vtk.vtkActor(); grids.SetMapper(gm)
gp = grids.GetProperty()
gp.SetColor(0.50, 0.52, 0.56); gp.SetDiffuse(0.75); gp.SetSpecular(0.35); gp.SetSpecularPower(30)
gp.SetAmbient(0.12)
ren.AddActor(grids)

# Damage texture on the accel downstream face (only y >= Ly half, matching the cut)
lut = vtk.vtkLookupTable(); lut.SetNumberOfTableValues(256)
import matplotlib
cmap = matplotlib.colormaps["inferno"]
for i in range(256):
    r, g, b, _ = cmap(i / 255)
    lut.SetTableValue(i, r, g, b, 1.0)
lut.SetRange(0, 1); lut.Build()
dmg_mapper = vtk.vtkPolyDataMapper()
dmg_actor = vtk.vtkActor()
dmg_actor.SetMapper(dmg_mapper)
ren.AddActor(dmg_actor)
bar = vtk.vtkScalarBarActor(); bar.SetLookupTable(lut); bar.SetTitle("erosion rate\num/khr")
bar.SetNumberOfLabels(4); bar.SetLabelFormat("%.0f"); bar.SetWidth(0.06); bar.SetHeight(0.35); bar.SetPosition(0.92, 0.55)
bar.GetTitleTextProperty().SetFontSize(12); bar.GetLabelTextProperty().SetFontSize(11)
ren.AddViewProp(bar)

title = vtk.vtkTextActor(); title.GetTextProperty().SetFontSize(18)
title.GetTextProperty().SetColor(0.95, 0.95, 0.95); title.SetPosition(15, 15)
ren.AddViewProp(title)
legend = vtk.vtkTextActor()
legend.SetInput("colour on accel face: erosion rate since warm-up    blue: beam ions    orange: CEX ions\n"
                "c = show/hide CEX ions   b = show/hide beam ions   v = face / side view   "
                "drag = rotate, scroll = zoom, r = reset view")
legend.GetTextProperty().SetFontSize(13); legend.GetTextProperty().SetColor(0.8, 0.82, 0.86)
legend.SetPosition(15, 45)
ren.AddViewProp(legend)

# ── 1D B-B profile chart (lower right) ────────────────────────────────
# B-B: x = Lx/2, from the centre hole (y = 1.5 Ly in the 2x2 view) through a
# pit, the mid-groove (y = Ly) and the mirror pit to the next hole (y = 0.5 Ly).
# Reference: NSTAR 8,200 h LDT centreline, Farnell (2007) Table 7.7; ffx sim.
T_PROJ_KH = 8.2
T_ACCEL = 510.0
ren.SetViewport(0.0, 0.0, 1.0, 1.0)
ren_chart = vtk.vtkRenderer(); ren_chart.SetViewport(0.58, 0.03, 0.99, 0.52)
ren_chart.SetBackground(0.105, 0.115, 0.15)
win.AddRenderer(ren_chart)       # same layer: clears its viewport to the panel colour

TXT, MUTED_T, GRIDC = (0.92, 0.93, 0.95), (0.62, 0.65, 0.72), (0.22, 0.24, 0.30)
chart = vtk.vtkChartXY()
chart.SetTitle("Accel grid B-B profile, projected to 8,200 h" +
               (f"  (yield x{YSCALE:g})" if YSCALE != 1.0 else ""))
tp = chart.GetTitleProperties(); tp.SetColor(*TXT); tp.SetFontSize(15); tp.SetBold(True)
for ax_id, lo, hi, label in ((vtk.vtkAxis.LEFT, 0, 560, "height above upstream face (\u00b5m)"),
                             (vtk.vtkAxis.BOTTOM, 0, Ly, "hole  |  pit  |  groove  |  pit  |  hole   (mm)")):
    a = chart.GetAxis(ax_id)
    a.SetBehavior(vtk.vtkAxis.FIXED); a.SetRange(lo, hi); a.SetTitle(label)
    a.GetPen().SetColorF(*MUTED_T); a.GetGridPen().SetColorF(*GRIDC)
    a.GetLabelProperties().SetColor(*MUTED_T); a.GetLabelProperties().SetFontSize(12)
    a.GetTitleProperties().SetColor(*TXT); a.GetTitleProperties().SetFontSize(13)
    a.GetTitleProperties().SetBold(False)
chart.SetShowLegend(True)
lg = chart.GetLegend()
lg.SetVerticalAlignment(vtk.vtkChartLegend.BOTTOM); lg.SetHorizontalAlignment(vtk.vtkChartLegend.LEFT)
lg.GetBrush().SetColorF(0.105, 0.115, 0.15, 0.9); lg.GetPen().SetColorF(*GRIDC)
lg.GetLabelProperties().SetColor(*TXT); lg.GetLabelProperties().SetFontSize(12)
ctx = vtk.vtkContextActor(); ctx.GetScene().AddItem(chart)
ren_chart.AddActor(ctx)


def make_table(cols):
    t = vtk.vtkTable()
    for name, vals in cols:
        arr = vtk.vtkFloatArray(); arr.SetName(name)
        for v in vals:
            arr.InsertNextValue(float(v))
        t.AddColumn(arr)
    return t


keep_tables = []
# Holes on the path: shaded bands (no material)
for k, (x0, x1) in enumerate(((0.0, RA_OUT), (Ly - RA_OUT, Ly))):
    t = make_table([("s", [x0, 0.5 * (x0 + x1), x1]), ("lo", [0, 0, 0]), ("hi", [560, 560, 560])])
    keep_tables.append(t)
    pa = chart.AddPlot(vtk.vtkChart.AREA)
    pa.SetInputData(t); pa.SetInputArray(0, "s"); pa.SetInputArray(1, "lo"); pa.SetInputArray(2, "hi")
    pa.SetColor(120, 128, 150, 110)
    pa.SetLabel("aperture (no material)")
    pa.SetLegendVisibility(k == 0)
# Original surface
t = make_table([("s", [0, Ly]), ("h", [T_ACCEL, T_ACCEL])]); keep_tables.append(t)
po = chart.AddPlot(vtk.vtkChart.LINE)
po.SetInputData(t, 0, 1); po.SetColorF(*MUTED_T); po.SetWidth(1.5)
po.GetPen().SetLineType(vtk.vtkPen.DASH_LINE); po.SetLabel("original surface")

sp = Ly / 2 - Ly / 6                      # pit positions along B-B
ref_tables = [
    ("NASA LDT 8,200 h: pit", [sp, Ly - sp], [T_ACCEL * (1 - 0.452)] * 2, (248, 113, 113), vtk.vtkMarkerUtilities.DIAMOND, 16),
    ("NASA LDT 8,200 h: mid-groove", [Ly / 2], [T_ACCEL * (1 - 0.082)], (248, 113, 113), vtk.vtkMarkerUtilities.SQUARE, 13),
    ("ffx simulation (Farnell 2007)", [sp, Ly / 2, Ly - sp],
     [T_ACCEL * (1 - 0.500), T_ACCEL * (1 - 0.286), T_ACCEL * (1 - 0.500)], (196, 181, 253), vtk.vtkMarkerUtilities.CROSS, 15),
]
# Eroded area under the simulated profile (filled from profile up to the surface)
sim_area = chart.AddPlot(vtk.vtkChart.AREA)
sim_area.SetColor(96, 165, 250, 95)
sim_area.SetLegendVisibility(False)
sim_plot = chart.AddPlot(vtk.vtkChart.LINE)
sim_plot.SetColor(96, 165, 250, 255); sim_plot.SetWidth(3.5); sim_plot.SetLabel("PYBEMCS-3D (rate \u00d7 8,200 h)")
for label, xs_, ys_, col, marker, size in ref_tables:
    t = make_table([("s", xs_), (label, ys_)]); keep_tables.append(t)
    pl = chart.AddPlot(vtk.vtkChart.POINTS)
    pl.SetInputData(t, 0, 1); pl.SetColor(*col, 255); pl.SetMarkerStyle(marker); pl.SetMarkerSize(size)
    pl.SetLabel(label)
chart_tables = []


def update_profile(s):
    """Rate along B-B from the damage map, projected to T_PROJ_KH."""
    D = s["D"]
    ny, nx = D.shape
    ix = int(round(0.5 * Lx / s["dx"]))
    iyc = int(round(0.5 * Ly / s["dx"]))
    col = YSCALE * D[:, ix] / s["tavg"] * 3.6e6 if s["tavg"] > 0 else np.zeros(ny)   # um/khr
    # Path: centre hole (iy = iyc) down to the groove (iy = 0) and back up
    path = np.concatenate([col[iyc::-1], col[1:iyc + 1]])
    sv = np.arange(path.size) * s["dx"]
    # Web only: outside the downstream hole edge of the two holes on the path
    web = (sv > RA_OUT) & (sv < Ly - RA_OUT)
    k = np.ones(3) / 3
    sm = np.convolve(path, k, mode="same")
    h = T_ACCEL - sm * T_PROJ_KH
    t = make_table([("s", sv[web]), ("height", h[web]), ("top", np.full(web.sum(), T_ACCEL))])
    chart_tables[:] = [t]
    sim_plot.SetInputData(t, 0, 1)
    sim_area.SetInputData(t); sim_area.SetInputArray(0, "s"); sim_area.SetInputArray(1, "height")
    sim_area.SetInputArray(2, "top")


trail_actors = deque()
show = {"cex": False, "beam": True, "view": "face"}   # CEX ions hidden by default
state = {"step": -1}


def points_actor(P, color, size, opacity):
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(P[:, :3], dtype=np.float32), deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts)
    vg = vtk.vtkVertexGlyphFilter(); vg.SetInputData(pd); vg.Update()
    m = vtk.vtkPolyDataMapper(); m.SetInputData(vg.GetOutput())
    a = vtk.vtkActor(); a.SetMapper(m)
    p = a.GetProperty(); p.SetColor(*color); p.SetPointSize(size); p.SetOpacity(opacity)
    p.SetRenderPointsAsSpheres(True)
    return a


def refresh(*_):
    try:
        s = read_snap()
    except Exception:
        return
    if s["step"] == state["step"]:
        return
    state["step"] = s["step"]

    # Ions: 2x2 mirror images, only the kept (y >= Ly) half
    P = mirror_points(s["P"], Lx, Ly)
    P = P[P[:, 1] >= Ly]
    beam, cex = P[P[:, 4] < 0.5], P[P[:, 4] > 0.5]
    if len(beam) > 60000:
        beam = beam[np.random.default_rng(0).choice(len(beam), 60000, replace=False)]
    new = [points_actor(beam, (0.35, 0.6, 1.0), 1.6, 0.3), points_actor(cex, (1.0, 0.55, 0.1), 5.0, 1.0)]
    new[0].SetVisibility(show["beam"]); new[1].SetVisibility(show["cex"])
    for a in new:
        ren.AddActor(a)
    trail_actors.append(new)
    while len(trail_actors) > 4:
        for a in trail_actors.popleft():
            ren.RemoveActor(a)
    for k, pair in enumerate(trail_actors):
        fade = 0.25 + 0.75 * (k + 1) / len(trail_actors)
        pair[0].GetProperty().SetOpacity(0.3 * fade)
        pair[1].GetProperty().SetOpacity(fade)

    # Damage rate texture on the accel downstream face
    if s["tavg"] > 0:
        R = YSCALE * s["D"] / s["tavg"] * 3.6e6         # um/khr
        R = 0.25 * (R + R[:, ::-1] + R[::-1, :] + R[::-1, ::-1])   # cell mirror symmetry
        # 3x3 mean (as in the calibration) so single-hit cells don't set the scale
        Rp = np.pad(R, 1, mode="edge")
        R = sum(Rp[1 + a:1 + a + R.shape[0], 1 + b:1 + b + R.shape[1]]
                for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9.0
        F = mirror2(R)
        pos = F[F > 0]
        vmax = float(np.percentile(pos, 95)) if pos.size > 10 else 1.0
    else:
        F = mirror2(np.zeros_like(s["D"])); vmax = 1.0
    ny2, nx2 = F.shape
    # Quad mesh over the accel material only (outside the downstream hole
    # edges, kept half y >= Ly), coloured by the rate at its corners
    h = s["dx"]
    xs = np.arange(nx2) * h; ys = np.arange(ny2) * h
    X, Y = np.meshgrid(xs, ys)
    centres = [(i * Lx, j * Ly) for i in range(3) for j in range(3)] + \
              [((i + 0.5) * Lx, (j + 0.5) * Ly) for i in range(2) for j in range(2)]
    dmin = np.full(X.shape, 1e9)
    for cx, cy in centres:
        dmin = np.minimum(dmin, np.hypot(X - cx, Y - cy))
    keep = (dmin > RA_OUT) & (Y >= Ly)
    # Colour scale from the web interior: the ring at the hole edge also
    # collects aperture-wall hits and would otherwise set the range
    interior = F[(dmin > RA_OUT + 0.08) & (F > 0)]
    if s["tavg"] > 0 and interior.size > 10:
        vmax = float(np.percentile(interior, 99))
    q = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:] & keep[1:, 1:]
    jj, ii = np.nonzero(q)
    idx = lambda j, i: j * nx2 + i
    quads = np.stack([np.full(ii.size, 4), idx(jj, ii), idx(jj, ii + 1), idx(jj + 1, ii + 1),
                      idx(jj + 1, ii)], axis=1).astype(np.int64).ravel()
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, s["za1"] + 0.004)], axis=1)
    vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(pts.astype(np.float32), deep=True))
    ca = vtk.vtkCellArray(); ca.SetCells(ii.size, ns.numpy_to_vtkIdTypeArray(quads, deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(vp); pd.SetPolys(ca)
    pd.GetPointData().SetScalars(ns.numpy_to_vtk(F.ravel().astype(np.float32), deep=True))
    dmg_mapper.SetInputData(pd)
    dmg_mapper.SetLookupTable(lut); dmg_mapper.SetScalarRange(0, vmax); dmg_mapper.ScalarVisibilityOn()
    lut.SetRange(0, vmax)

    update_profile(s)
    phase = "warm-up" if s["step"] <= s["warm"] else "accumulating erosion"
    title.SetInput(f"NSTAR TH15 erosion run   step {s['step']:,} / {s['total']:,}   ({phase}, "
                   f"{len(cex) // 4:,} CEX ions in view)")
    win.Render()


refresh()
def reset_camera():
    cam = ren.GetActiveCamera()
    if show["view"] == "face":
        # Downstream, looking back at the accel grid's downstream face (the
        # erosion map), tilted so the kept half (y >= Ly) faces the camera
        cam.SetFocalPoint(Lx, 1.35 * Ly, s0["za1"])
        cam.SetPosition(Lx + 1.5, 1.35 * Ly - 4.5, s0["za1"] + 6.5)
        cam.SetViewUp(0, 1, 0)
    else:
        # Side view into the cut-away: beam (z) left to right, x up
        zc = (s0["zs0"] + s0["za1"]) / 2 + 1.0
        cam.SetFocalPoint(Lx, Ly, zc)
        cam.SetPosition(Lx - 3.0, Ly - 11.0, zc - 2.5)
        cam.SetViewUp(-1, 0, 0)
    cam.SetViewAngle(35)
    ren.ResetCameraClippingRange()


def on_key(obj, _):
    k = obj.GetKeySym()
    if k == "r":
        reset_camera()
    elif k in ("c", "b"):
        key = "cex" if k == "c" else "beam"
        show[key] = not show[key]
        for pair in trail_actors:
            pair[0 if key == "beam" else 1].SetVisibility(show[key])
    elif k == "v":
        show["view"] = "side" if show["view"] == "face" else "face"
        reset_camera()
    win.Render()


reset_camera()
iren.AddObserver("KeyPressEvent", on_key)

light = vtk.vtkLightKit(); light.SetKeyLightIntensity(0.55); light.AddLightsToRenderer(ren)
if SHOT:
    win.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(win); w2i.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(SHOT); wr.SetInputConnection(w2i.GetOutputPort()); wr.Write()
    sys.exit(0)
iren.Initialize()
iren.AddObserver("TimerEvent", refresh)
iren.CreateRepeatingTimer(3000)
win.Render()
iren.Start()

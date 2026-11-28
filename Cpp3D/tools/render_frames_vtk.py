"""Off-screen VTK renderer for PY-BEMCS 3D frame dumps (geom.bin, cells.bin, fNNNN.bin).

usage: python render_vtk.py SRC OUTDIR [--orbit N] [--every K]
env:   TITLE, SUBTITLE, CUT (1 = half-section along x), AZIM0, ELEV0, AZIM_SWEEP, DOLLY
"""
import os, sys, glob, math, argparse
import numpy as np
import vtk
from vtk.util import numpy_support as ns

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--orbit", type=int, default=0, help="extra orbit frames on the last state")
ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=-1)
ap.add_argument("--size", default="1280x720")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W, H = map(int, a.size.split("x"))

with open(f"{a.src}/geom.bin", "rb") as f:
    nx, ny, nz = np.frombuffer(f.read(12), np.int32)
    dx, dy, dz = np.frombuffer(f.read(24), np.float64)
with open(f"{a.src}/cells.bin", "rb") as f:
    nc = np.frombuffer(f.read(4), np.int32)[0]
    cells = np.frombuffer(f.read(4 * nc), np.int32)
    which = np.frombuffer(f.read(nc), np.uint8)
files = sorted(glob.glob(f"{a.src}/f*.bin"))
last = len(files) - 1 if a.last < 0 else a.last
Lx, Ly, Lz = (nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz
cut = os.environ.get("CUT", "1") == "1"
cxw = (nx // 2) * dx

def load(fn):
    with open(fn, "rb") as f:
        step, _ = np.frombuffer(f.read(8), np.int32)
        f.read(4 * nz * nx)
        n = np.frombuffer(f.read(4), np.int32)[0]
        P = np.frombuffer(f.read(20 * n), np.float32).reshape(n, 5)
        div, sad = np.frombuffer(f.read(8), np.float32)
        dmg = np.frombuffer(f.read(4 * nc), np.float32)
        alive = np.frombuffer(f.read(nc), np.uint8).astype(bool)
    return step, P, div, sad, dmg, alive

# ── Electrode surfaces (one per grid) ─────────────────────────────────
def electrode_actor(k, alive, color):
    vol = np.zeros(nz * ny * nx, np.float32)
    sel = (which == k) & alive
    vol[cells[sel]] = 1.0
    vol = vol.reshape(nz, ny, nx)
    if cut:
        vol[:, :, : nx // 2] = 0.0          # keep x >= centre: capped section
    vol = np.pad(vol, 1)                   # close the surface at domain faces
    img = vtk.vtkImageData()
    img.SetDimensions(nx + 2, ny + 2, nz + 2)
    img.SetSpacing(dx, dy, dz)
    img.SetOrigin(-dx, -dy, -dz)
    img.GetPointData().SetScalars(ns.numpy_to_vtk(vol.ravel(), deep=True))
    sm = vtk.vtkImageGaussianSmooth(); sm.SetInputData(img)
    sm.SetStandardDeviations(0.9, 0.9, 0.9); sm.SetRadiusFactors(2, 2, 2)
    fe = vtk.vtkFlyingEdges3D(); fe.SetInputConnection(sm.GetOutputPort()); fe.SetValue(0, 0.5)
    nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(fe.GetOutputPort())
    nm.SetFeatureAngle(50); nm.SplittingOn(); nm.ConsistencyOn()
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(nm.GetOutputPort()); m.ScalarVisibilityOff()
    act = vtk.vtkActor(); act.SetMapper(m)
    pr = act.GetProperty()
    pr.SetColor(*color); pr.SetInterpolationToPhong()
    pr.SetAmbient(0.18); pr.SetDiffuse(0.78); pr.SetSpecular(0.55); pr.SetSpecularPower(45)
    return act

ren = vtk.vtkRenderer()
ren.SetBackground(0.035, 0.043, 0.07); ren.SetBackground2(0.13, 0.15, 0.21); ren.GradientBackgroundOn()
ren.UseFXAAOn()
lk = vtk.vtkLightKit(); lk.SetKeyLightIntensity(0.95); lk.AddLightsToRenderer(ren)

rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(W, H); rw.SetMultiSamples(8)
rw.AddRenderer(ren)

step0, P0, *_rest, alive0 = load(files[last])
ren.AddActor(electrode_actor(0, alive0, (0.78, 0.80, 0.84)))   # screen: light steel
ren.AddActor(electrode_actor(1, alive0, (0.55, 0.58, 0.64)))   # accel: darker steel

outline = vtk.vtkOutlineSource(); outline.SetBounds(0, Lx, 0, Ly, 0, Lz)
om = vtk.vtkPolyDataMapper(); om.SetInputConnection(outline.GetOutputPort())
oa = vtk.vtkActor(); oa.SetMapper(om); oa.GetProperty().SetColor(0.45, 0.55, 0.7); oa.GetProperty().SetOpacity(0.35)
ren.AddActor(oa)

# ── Particles ─────────────────────────────────────────────────────────
lut = vtk.vtkLookupTable(); lut.SetNumberOfTableValues(256); lut.SetRange(0, 2000)
stops = [(0.0, (0.16, 0.44, 0.86)), (0.3, (0.16, 0.78, 0.78)), (0.55, (0.96, 0.95, 0.73)),
         (0.8, (1.0, 0.69, 0.0)), (1.0, (1.0, 0.42, 0.30))]
for i in range(256):
    t = i / 255
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0); c = [c0[j] + u * (c1[j] - c0[j]) for j in range(3)]; break
    lut.SetTableValue(i, *c, 1.0)
lut.Build()

pts_poly = vtk.vtkPolyData()
pm = vtk.vtkPointGaussianMapper(); pm.SetInputData(pts_poly)
pm.SetScaleFactor(0.022); pm.EmissiveOn()
pm.SetColorModeToDirectScalars(); pm.SetScalarModeToUsePointData()
pa = vtk.vtkActor(); pa.SetMapper(pm); ren.AddActor(pa)

def set_particles(P):
    if cut:
        P = P[P[:, 0] >= cxw - 0.15]
    up = P[:, 2] < 1.0                                        # source plasma
    keep = ~up | (np.arange(len(P)) % 4 == 0)                 # thin the plasma cloud
    P = P[keep]; up = up[keep]
    rgba = np.zeros((len(P), 4), np.uint8)
    e = np.clip(P[:, 3] / 2000.0, 0, 1)
    cols = np.array([lut.GetTableValue(int(v * 255))[:3] for v in np.linspace(0, 1, 256)])
    rgba[:, :3] = (cols[(e * 255).astype(int)] * 255).astype(np.uint8)
    rgba[:, 3] = 230
    rgba[up, 3] = 28
    cex = P[:, 4] > 0.5
    rgba[cex] = (255, 61, 245, 255)
    xyz = np.ascontiguousarray(P[:, :3])
    vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(xyz, deep=True))
    pts_poly.SetPoints(vp)
    ca = ns.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR); ca.SetNumberOfComponents(4)
    pts_poly.GetPointData().SetScalars(ca)
    pts_poly.Modified()

# ── Text overlays ─────────────────────────────────────────────────────
def text(s, x, y, size, color=(0.92, 0.93, 0.95), bold=False, font="Inter"):
    t = vtk.vtkTextActor(); t.SetInput(s)
    tp = t.GetTextProperty(); tp.SetFontSize(size); tp.SetColor(*color); tp.SetBold(bold)
    tp.SetFontFamilyToArial()
    t.SetDisplayPosition(x, y); ren.AddViewProp(t); return t
text(os.environ.get("TITLE", "PY-BEMCS 3D"), 36, H - 52, 24, bold=True)
text(os.environ.get("SUBTITLE", ""), 36, H - 82, 15, color=(0.72, 0.75, 0.80))
info = text("", 36, 26, 16, color=(0.82, 0.84, 0.88))
sb = vtk.vtkScalarBarActor(); sb.SetLookupTable(lut); sb.SetOrientationToHorizontal()
sb.SetTitle("ion energy (eV)"); sb.SetNumberOfLabels(5); sb.SetLabelFormat("%.0f")
sb.SetPosition(0.74, 0.04); sb.SetWidth(0.23); sb.SetHeight(0.10); sb.SetBarRatio(0.3)
sb.UnconstrainedFontSizeOn()
for tp in (sb.GetTitleTextProperty(), sb.GetLabelTextProperty()):
    tp.SetColor(0.85, 0.87, 0.9); tp.SetFontSize(13); tp.ItalicOff(); tp.ShadowOff(); tp.BoldOff()
ren.AddViewProp(sb)
text("magenta: charge-exchange ions", int(W * 0.74), 112, 13, color=(1.0, 0.45, 0.95))

# ── Camera ────────────────────────────────────────────────────────────
cam = ren.GetActiveCamera()
C = np.array([Lx / 2 + (0.6 if cut else 0), Ly / 2 + 0.35, Lz / 2 - 0.3])
dist = float(os.environ.get("DOLLY", 1.0)) * 2.5 * max(Lx, Ly, Lz)
def place(az, el):
    """Camera on the cut-face (-x) side; beam (+z) runs left to right, y up.
    az swings the camera towards upstream (-z), el raises it."""
    az, el = math.radians(az), math.radians(el)
    d = np.array([-math.cos(el) * math.cos(az), math.sin(el), -math.cos(el) * math.sin(az)])
    cam.SetFocalPoint(*C); cam.SetPosition(*(C + dist * d))
    cam.SetViewUp(0, 1, 0); cam.SetViewAngle(30); ren.ResetCameraClippingRange()

az0 = float(os.environ.get("AZIM0", 25)); el0 = float(os.environ.get("ELEV0", 18))
sweep = float(os.environ.get("AZIM_SWEEP", 15))

w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.ReadFrontBufferOff()
png = vtk.vtkPNGWriter(); png.SetInputConnection(w2i.GetOutputPort())
def shot(name):
    rw.Render(); w2i.Modified(); png.SetFileName(f"{a.out}/{name}.png"); png.Write()

n = last - a.first + 1
for k, fi in enumerate(range(a.first, last + 1)):
    step, P, div, sad, dmg, alive = load(files[fi])
    set_particles(P)
    s = f"t = {step:5d} ns (sim)"
    if not np.isnan(div): s += f"     95% divergence {div:4.1f}°"
    s += f"     min. axis potential {sad:5.0f} V"
    info.SetInput(s)
    t = fi / max(len(files) - 1, 1)        # global, so chunks join smoothly
    place(az0 + sweep * t, el0 - 4 * t)
    shot(f"p{fi:04d}")
for k in range(a.orbit):
    t = k / a.orbit
    place(az0 + sweep + 360 * t, el0 - 4 + 8 * math.sin(2 * math.pi * t))
    shot(f"o{k:04d}")
print("rendered", n, "frames +", a.orbit, "orbit")

"""Side-by-side (stacked) 3D VTK render of two runs: without / with neutralization.

usage: python render_neut_vtk.py OFF_DIR ON_DIR OUTDIR [--first A --last B --orbit N]
Frame files: geom.bin, cells.bin, fNNNN.bin (+ optional electron block).
"""
import os, sys, glob, math, argparse
import numpy as np
import vtk
from vtk.util import numpy_support as ns

ap = argparse.ArgumentParser()
ap.add_argument("off"); ap.add_argument("on"); ap.add_argument("out")
ap.add_argument("--first", type=int, default=0); ap.add_argument("--last", type=int, default=-1)
ap.add_argument("--orbit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W, H = 1280, 1080

def header(d):
    with open(f"{d}/geom.bin", "rb") as f:
        nx, ny, nz = np.frombuffer(f.read(12), np.int32)
        dx, dy, dz = np.frombuffer(f.read(24), np.float64)
    with open(f"{d}/cells.bin", "rb") as f:
        nc = np.frombuffer(f.read(4), np.int32)[0]
        cells = np.frombuffer(f.read(4 * nc), np.int32)
        which = np.frombuffer(f.read(nc), np.uint8)
    return nx, ny, nz, dx, dy, dz, nc, cells, which

nx, ny, nz, dx, dy, dz, nc, cells, which = header(a.off)
Lx, Ly, Lz = (nx - 1) * dx, (ny - 1) * dy, (nz - 1) * dz
cxw = (nx // 2) * dx

def load(d, fi):
    fn = f"{d}/f{fi:04d}.bin"
    with open(fn, "rb") as f:
        step, _ = np.frombuffer(f.read(8), np.int32)
        f.read(4 * nz * nx)
        n = np.frombuffer(f.read(4), np.int32)[0]
        P = np.frombuffer(f.read(20 * n), np.float32).reshape(n, 5)
        div, sad = np.frombuffer(f.read(8), np.float32)
        f.read(4 * nc); f.read(nc)
        rest = f.read(4)
        E = np.zeros((0, 3), np.float32)
        if len(rest) == 4:
            ne = np.frombuffer(rest, np.int32)[0]
            E = np.frombuffer(f.read(12 * ne), np.float32).reshape(ne, 3)
    return step, P, div, E

def electrode_actor(k, color):
    vol = np.zeros(nz * ny * nx, np.float32)
    vol[cells[which == k]] = 1.0
    vol = vol.reshape(nz, ny, nx)
    vol[:, :, : nx // 2] = 0.0
    vol = np.pad(vol, 1)
    img = vtk.vtkImageData(); img.SetDimensions(nx + 2, ny + 2, nz + 2)
    img.SetSpacing(dx, dy, dz); img.SetOrigin(-dx, -dy, -dz)
    img.GetPointData().SetScalars(ns.numpy_to_vtk(vol.ravel(), deep=True))
    sm = vtk.vtkImageGaussianSmooth(); sm.SetInputData(img)
    sm.SetStandardDeviations(0.9, 0.9, 0.9); sm.SetRadiusFactors(2, 2, 2)
    fe = vtk.vtkFlyingEdges3D(); fe.SetInputConnection(sm.GetOutputPort()); fe.SetValue(0, 0.5)
    nm = vtk.vtkPolyDataNormals(); nm.SetInputConnection(fe.GetOutputPort()); nm.SetFeatureAngle(50)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(nm.GetOutputPort()); m.ScalarVisibilityOff()
    act = vtk.vtkActor(); act.SetMapper(m)
    pr = act.GetProperty(); pr.SetColor(*color); pr.SetInterpolationToPhong()
    pr.SetAmbient(0.18); pr.SetDiffuse(0.78); pr.SetSpecular(0.5); pr.SetSpecularPower(40)
    return act

lut = vtk.vtkLookupTable(); lut.SetNumberOfTableValues(256); lut.SetRange(0, 1200)
stops = [(0.0, (0.16, 0.44, 0.86)), (0.3, (0.16, 0.78, 0.78)), (0.55, (0.96, 0.95, 0.73)),
         (0.8, (1.0, 0.69, 0.0)), (1.0, (1.0, 0.42, 0.30))]
cols = np.zeros((256, 3))
for i in range(256):
    t = i / 255
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            u = (t - t0) / (t1 - t0); cols[i] = [c0[j] + u * (c1[j] - c0[j]) for j in range(3)]; break
    lut.SetTableValue(i, *cols[i], 1.0)
lut.Build()

def splat_actor(scale):
    poly = vtk.vtkPolyData()
    m = vtk.vtkPointGaussianMapper(); m.SetInputData(poly); m.SetScaleFactor(scale)
    m.EmissiveOn(); m.SetColorModeToDirectScalars(); m.SetScalarModeToUsePointData()
    act = vtk.vtkActor(); act.SetMapper(m)
    return act, poly

def set_points(poly, xyz, rgba):
    vp = vtk.vtkPoints(); vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(xyz, np.float32), deep=True))
    poly.SetPoints(vp)
    ca = ns.numpy_to_vtk(np.ascontiguousarray(rgba, np.uint8), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    ca.SetNumberOfComponents(4); poly.GetPointData().SetScalars(ca); poly.Modified()

def ion_rgba(P):
    up = P[:, 2] < 1.0
    keep = ~up | (np.arange(len(P)) % 4 == 0)
    P = P[keep]; up = up[keep]
    e = np.clip(P[:, 3] / 1200.0, 0, 1)
    rgba = np.zeros((len(P), 4), np.uint8)
    rgba[:, :3] = (cols[(e * 255).astype(int)] * 255).astype(np.uint8); rgba[:, 3] = 235
    rgba[up, 3] = 28
    rgba[P[:, 4] > 0.5] = (255, 61, 245, 255)
    return P[:, :3], rgba

rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(W, H); rw.SetMultiSamples(8)
views = []
for vi, (title, tcol) in enumerate([
        ("Without neutralization: space charge raises the drift potential, the beam blows up", (1.0, 0.54, 0.5)),
        ("With neutralizing electrons (green): space charge compensated, the beam stays narrow", (0.55, 0.91, 0.66))]):
    ren = vtk.vtkRenderer()
    ren.SetViewport(0, 0.5 if vi == 0 else 0.0, 1, 1.0 if vi == 0 else 0.5)
    ren.SetBackground(0.035, 0.043, 0.07); ren.SetBackground2(0.13, 0.15, 0.21); ren.GradientBackgroundOn()
    ren.UseFXAAOn()
    vtk.vtkLightKit().AddLightsToRenderer(ren)
    ren.AddActor(electrode_actor(0, (0.78, 0.80, 0.84)))
    ren.AddActor(electrode_actor(1, (0.55, 0.58, 0.64)))
    ia, ipoly = splat_actor(0.05); ren.AddActor(ia)
    ea, epoly = splat_actor(0.035); ren.AddActor(ea)
    t = vtk.vtkTextActor(); t.SetInput(title); tp = t.GetTextProperty()
    tp.SetFontSize(19); tp.SetBold(True); tp.SetColor(*tcol); tp.SetFontFamilyToArial()
    t.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    t.SetPosition(0.022, 0.915); ren.AddViewProp(t)
    info = vtk.vtkTextActor(); ip = info.GetTextProperty(); ip.SetFontSize(15); ip.SetColor(0.82, 0.84, 0.88)
    ip.SetFontFamilyToArial()
    info.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    info.SetPosition(0.022, 0.035); ren.AddViewProp(info)
    rw.AddRenderer(ren)
    views.append(dict(ren=ren, ipoly=ipoly, epoly=epoly, info=info))

# shared camera
cam = views[0]["ren"].GetActiveCamera()
views[1]["ren"].SetActiveCamera(cam)
C = np.array([Lx / 2 + 1.0, Ly / 2, Lz / 2 + 1.5])
dist = 1.45 * Lz
def place(az, el):
    az, el = math.radians(az), math.radians(el)
    d = np.array([-math.cos(el) * math.cos(az), math.sin(el), -math.cos(el) * math.sin(az)])
    cam.SetFocalPoint(*C); cam.SetPosition(*(C + dist * d)); cam.SetViewUp(0, 1, 0); cam.SetViewAngle(30)
    for v in views: v["ren"].ResetCameraClippingRange()

w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.ReadFrontBufferOff()
png = vtk.vtkPNGWriter(); png.SetInputConnection(w2i.GetOutputPort())
def shot(name):
    rw.Render(); w2i.Modified(); png.SetFileName(f"{a.out}/{name}.png"); png.Write()

n_off = len(glob.glob(f"{a.off}/f*.bin")); n_on = len(glob.glob(f"{a.on}/f*.bin"))
N = min(n_off, n_on)
last = N - 1 if a.last < 0 else a.last
for fi in range(a.first, last + 1):
    for v, d in zip(views, (a.off, a.on)):
        step, P, div, E = load(d, fi)
        P = P[P[:, 0] >= cxw - 0.2]
        xyz, rgba = ion_rgba(P)
        set_points(v["ipoly"], xyz, rgba)
        if len(E):
            E = E[E[:, 0] >= cxw - 0.2]
            er = np.zeros((len(E), 4), np.uint8); er[:] = (52, 199, 89, 70)
            set_points(v["epoly"], E, er)
        else:
            set_points(v["epoly"], np.zeros((0, 3)), np.zeros((0, 4)))
        s = f"t = {step:5d} ns"
        if not np.isnan(div): s += f"     95% divergence {div:4.1f}°"
        v["info"].SetInput(s)
    t = fi / max(N - 1, 1)
    place(28 + 10 * t, 22 - 4 * t)
    shot(f"p{fi:04d}")
for k in range(a.orbit):
    t = k / a.orbit
    place(38 + 360 * t, 18 + 8 * math.sin(2 * math.pi * t))
    shot(f"o{k:04d}")
print("done")

#include "gui/SimulationView3D.h"
#include <algorithm>
#include <cmath>

#ifdef USE_VTK
#include <QTimer>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkPointData.h>
#include <vtkFloatArray.h>
#include <vtkDoubleArray.h>
#include <vtkUnsignedCharArray.h>
#include <vtkPolyDataMapper.h>
#include <vtkPointGaussianMapper.h>
#include <vtkProperty.h>
#include <vtkCamera.h>
#include <vtkTextProperty.h>
#include <vtkAxesActor.h>
#include <vtkCaptionActor2D.h>
#include <vtkOrientationMarkerWidget.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkCellArray.h>
#include <vtkOutlineSource.h>
#include <vtkImageData.h>
#include <vtkImageGaussianSmooth.h>
#include <vtkFlyingEdges3D.h>
#include <vtkPolyDataNormals.h>
#include <vtkContourFilter.h>
#include <vtkLightKit.h>
#endif

namespace BEMCS {

#ifdef USE_VTK

namespace {
// Viridis (perceptually uniform) for field slices
void buildViridis(vtkLookupTable* lut) {
    static const double v[][3] = {
        {0.267, 0.005, 0.329}, {0.283, 0.141, 0.458}, {0.254, 0.265, 0.530},
        {0.207, 0.372, 0.553}, {0.164, 0.471, 0.558}, {0.128, 0.567, 0.551},
        {0.135, 0.659, 0.518}, {0.267, 0.749, 0.441}, {0.478, 0.821, 0.318},
        {0.741, 0.873, 0.150}, {0.993, 0.906, 0.144}};
    const int n = 11, N = 256;
    lut->SetNumberOfTableValues(N);
    for (int i = 0; i < N; i++) {
        double t = double(i) / (N - 1) * (n - 1);
        int k = std::min(int(t), n - 2);
        double u = t - k;
        lut->SetTableValue(i, v[k][0] + u * (v[k + 1][0] - v[k][0]),
                           v[k][1] + u * (v[k + 1][1] - v[k][1]),
                           v[k][2] + u * (v[k + 1][2] - v[k][2]), 1.0);
    }
    lut->Build();
}
inline double easeInOut(double t) { return t < 0.5 ? 4 * t * t * t : 1 - std::pow(-2 * t + 2, 3) / 2; }
} // namespace

SimulationView3D::SimulationView3D(QWidget* parent)
    : QVTKOpenGLNativeWidget(parent) {
    setupPipeline();
}

void SimulationView3D::setupPipeline() {
    auto renWin = vtkSmartPointer<vtkGenericOpenGLRenderWindow>::New();
    renWin->SetMultiSamples(qEnvironmentVariableIsSet("BEMCS_MSAA") ? qEnvironmentVariableIntValue("BEMCS_MSAA") : 8);
    renWin->SetAlphaBitPlanes(1);
    setRenderWindow(renWin);

    renderer_ = vtkSmartPointer<vtkRenderer>::New();
    // Soft studio gradient (light, macOS-like)
    renderer_->SetBackground(0.86, 0.87, 0.90);    // bottom
    renderer_->SetBackground2(0.985, 0.985, 0.99); // top
    renderer_->GradientBackgroundOn();
    renderer_->UseFXAAOn();
    if (qEnvironmentVariableIntValue("BEMCS_NO_PEEL") == 0) {
        renderer_->SetUseDepthPeeling(1);
        renderer_->SetMaximumNumberOfPeels(8);
    }
    renWin->AddRenderer(renderer_);

    auto lightKit = vtkSmartPointer<vtkLightKit>::New();
    lightKit->SetKeyLightIntensity(0.9);
    lightKit->AddLightsToRenderer(renderer_);

    // Field colour map + colour bar
    lut_ = vtkSmartPointer<vtkLookupTable>::New();
    buildViridis(lut_);
    colorBar_ = vtkSmartPointer<vtkScalarBarActor>::New();
    colorBar_->SetLookupTable(lut_);
    colorBar_->SetTitle("Potential (V)");
    colorBar_->SetNumberOfLabels(5);
    colorBar_->SetLabelFormat("%.0f");
    colorBar_->SetPosition(0.86, 0.18);
    colorBar_->SetWidth(0.06);
    colorBar_->SetHeight(0.62);
    colorBar_->SetBarRatio(0.22);
    colorBar_->SetTextPad(4);
    colorBar_->UnconstrainedFontSizeOn();
    for (auto* tp : {colorBar_->GetTitleTextProperty(), colorBar_->GetLabelTextProperty()}) {
        tp->SetColor(0.24, 0.24, 0.26);
        tp->SetFontSize(12);
        tp->ShadowOff(); tp->ItalicOff(); tp->BoldOff();
        tp->SetFontFamilyToArial();
    }
    renderer_->AddViewProp(colorBar_);  // AddActor2D was removed in VTK 9.4+

    // Damage colour ramp for electrodes: steel -> amber -> red
    damageLut_ = vtkSmartPointer<vtkLookupTable>::New();
    damageLut_->SetNumberOfTableValues(256);
    for (int i = 0; i < 256; i++) {
        double t = i / 255.0;
        double r, g, b;
        if (t < 0.5) { double u = t / 0.5; r = 0.74 + u * (1.00 - 0.74); g = 0.76 + u * (0.62 - 0.76); b = 0.80 + u * (0.20 - 0.80); }
        else { double u = (t - 0.5) / 0.5; r = 1.0 - u * 0.12; g = 0.62 - u * 0.47; b = 0.20 - u * 0.05; }
        damageLut_->SetTableValue(i, r, g, b, 1.0);
    }
    damageLut_->SetRange(0.0, 1.0);
    damageLut_->Build();

    gridActor_ = vtkSmartPointer<vtkActor>::New();
    gridSurface_ = vtkSmartPointer<vtkPolyData>::New();
    {
        auto m = vtkSmartPointer<vtkPolyDataMapper>::New();
        m->SetInputData(gridSurface_);
        m->SetLookupTable(damageLut_);
        m->SetScalarRange(0.0, 1.0);
        gridActor_->SetMapper(m);
        auto* pr = gridActor_->GetProperty();
        pr->SetColor(0.74, 0.76, 0.80);        // brushed steel
        pr->SetInterpolationToPhong();
        pr->SetAmbient(0.15); pr->SetDiffuse(0.8);
        pr->SetSpecular(0.55); pr->SetSpecularPower(50);
    }
    particleActor_ = vtkSmartPointer<vtkActor>::New();
    electronActor_ = vtkSmartPointer<vtkActor>::New();
    sliceActor_ = vtkSmartPointer<vtkActor>::New();
    contourActor_ = vtkSmartPointer<vtkActor>::New();
    domainBoxActor_ = vtkSmartPointer<vtkActor>::New();
    for (auto& a : {domainBoxActor_, gridActor_, sliceActor_, contourActor_, particleActor_, electronActor_}) {
        a->SetVisibility(false);
        renderer_->AddActor(a);
    }

    // Orientation axes in the corner
    if (interactor()) {
        auto style = vtkSmartPointer<vtkInteractorStyleTrackballCamera>::New();
        interactor()->SetInteractorStyle(style);
        auto axes = vtkSmartPointer<vtkAxesActor>::New();
        axes->SetShaftTypeToCylinder();
        axes->SetCylinderRadius(0.04);
        axes->SetConeRadius(0.5);
        axes->SetTotalLength(1, 1, 1);
        for (auto* cap : {axes->GetXAxisCaptionActor2D(), axes->GetYAxisCaptionActor2D(), axes->GetZAxisCaptionActor2D()}) {
            auto* tp = cap->GetCaptionTextProperty();
            tp->SetColor(0.24, 0.24, 0.26); tp->ShadowOff(); tp->ItalicOff(); tp->SetFontFamilyToArial();
        }
        axes->GetZAxisShaftProperty()->SetColor(0.0, 0.48, 1.0);   // beam axis in accent blue
        axes->GetZAxisTipProperty()->SetColor(0.0, 0.48, 1.0);
        auto widget = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
        widget->SetOrientationMarker(axes);
        widget->SetInteractor(interactor());
        widget->SetViewport(0.0, 0.0, 0.14, 0.2);
        widget->SetEnabled(1);
        widget->InteractiveOff();
        orientation_ = widget;
    }

    camTimer_ = new QTimer(this);
    camTimer_->setInterval(16);   // ~60 fps camera animation
    connect(camTimer_, &QTimer::timeout, this, [this]() {
        const int N = 36;          // ~0.6 s
        camStep_++;
        double t = easeInOut(std::min(1.0, camStep_ / double(N)));
        double v[3][3];
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 3; j++) v[k][j] = camFrom_[k][j] + t * (camTo_[k][j] - camFrom_[k][j]);
        auto* cam = renderer_->GetActiveCamera();
        cam->SetPosition(v[0]); cam->SetFocalPoint(v[1]); cam->SetViewUp(v[2]);
        cam->OrthogonalizeViewUp();
        renderer_->ResetCameraClippingRange();
        renderWindow()->Render();
        if (camStep_ >= N) camTimer_->stop();
    });
}

// Smooth electrode surface: Gaussian-blurred solid mask -> iso-surface at
// 0.5 -> normals. The z = 0 plasma plane is not metal and is excluded. With
// the cut plane on, the near half is removed before contouring so the
// section comes out closed (capped) rather than hollow.
void SimulationView3D::buildElectrodeSurface(const Grid3D& grid) {
    const int nx = grid.nx, ny = grid.ny, nz = grid.nz;
    const int px = nx + 2, py = ny + 2, pz = nz + 2;   // one-voxel zero padding
    auto img = vtkSmartPointer<vtkImageData>::New();
    img->SetDimensions(px, py, pz);
    img->SetSpacing(grid.dx, grid.dy, grid.dz);
    img->SetOrigin(-grid.dx, -grid.dy, -grid.dz);
    auto arr = vtkSmartPointer<vtkFloatArray>::New();
    arr->SetNumberOfValues(static_cast<vtkIdType>(px) * py * pz);
    float* d = arr->GetPointer(0);
    std::fill(d, d + static_cast<size_t>(px) * py * pz, 0.0f);

    for (int iz = 1; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++) {
                if (!grid.isBound[grid.idx(ix, iy, iz)]) continue;
                if (cutPlaneEnabled_) {
                    if (cutAxis_ == CutAxis::X && ix < nx / 2) continue;
                    if (cutAxis_ == CutAxis::Y && iy < ny / 2) continue;
                    if (cutAxis_ == CutAxis::Z && iz < nz / 2) continue;
                }
                d[(static_cast<size_t>(iz + 1) * py + (iy + 1)) * px + (ix + 1)] = 1.0f;
            }
    img->GetPointData()->SetScalars(arr);

    auto blur = vtkSmartPointer<vtkImageGaussianSmooth>::New();
    blur->SetInputData(img);
    blur->SetStandardDeviations(0.85, 0.85, 0.85);
    blur->SetRadiusFactors(2.0, 2.0, 2.0);
    auto iso = vtkSmartPointer<vtkFlyingEdges3D>::New();
    iso->SetInputConnection(blur->GetOutputPort());
    iso->SetValue(0, 0.5);
    iso->ComputeNormalsOff();
    auto normals = vtkSmartPointer<vtkPolyDataNormals>::New();
    normals->SetInputConnection(iso->GetOutputPort());
    normals->SetFeatureAngle(55.0);
    normals->SplittingOn();
    normals->ConsistencyOn();
    normals->Update();
    gridSurface_->DeepCopy(normals->GetOutput());
}

// Colour the surface by the damage of the nearest grid node (0..1). Without
// damage the surface uses the plain steel colour.
void SimulationView3D::colourElectrodes(const Grid3D& grid) {
    auto* mapper = vtkPolyDataMapper::SafeDownCast(gridActor_->GetMapper());
    double maxD = 0.0;
    for (size_t i = 0; i < grid.totalCells; i++) maxD = std::max(maxD, grid.damage[i]);
    if (!(showDamage_ || maxD > 1e-3) || gridSurface_->GetNumberOfPoints() == 0) {
        mapper->ScalarVisibilityOff();
        return;
    }
    const vtkIdType n = gridSurface_->GetNumberOfPoints();
    auto dm = vtkSmartPointer<vtkFloatArray>::New();
    dm->SetName("damage");
    dm->SetNumberOfValues(n);
    for (vtkIdType i = 0; i < n; i++) {
        double p[3];
        gridSurface_->GetPoint(i, p);
        // search the 2x2x2 neighbourhood for the most damaged solid node
        int ix = std::clamp(int(std::floor(p[0] / grid.dx)), 0, grid.nx - 2);
        int iy = std::clamp(int(std::floor(p[1] / grid.dy)), 0, grid.ny - 2);
        int iz = std::clamp(int(std::floor(p[2] / grid.dz)), 0, grid.nz - 2);
        double best = 0.0;
        for (int c = 0; c < 8; c++) {
            size_t id = grid.idx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1));
            best = std::max(best, grid.damage[id]);
        }
        dm->SetValue(i, static_cast<float>(std::min(best, 1.0)));
    }
    gridSurface_->GetPointData()->SetScalars(dm);
    mapper->ScalarVisibilityOn();
    mapper->SetScalarModeToUsePointData();
}

// Particles as soft round splats in Apple system colours:
// ions systemBlue, CEX ions systemPink, electrons systemGreen.
void SimulationView3D::updateParticles(const Simulator3D& sim) {
    const auto& ions = sim.getIons();
    const auto& elecs = sim.getElectrons();
    // One sampling stride for both species, so the drawn green/blue density
    // ratio is the real electron/ion ratio (macro-particles share a weight).
    // Separate strides undersampled the downstream ions (most ions sit
    // upstream of the grids) and let the electrons blanket the beam.
    const size_t maxRender = 90000;
    size_t liveI = 0, liveE = 0;
    for (size_t i = 0; i < ions.count; i++) liveI += ions.alive[i] ? 1 : 0;
    for (size_t i = 0; i < elecs.count; i++) liveE += elecs.alive[i] ? 1 : 0;
    const size_t stride = std::max<size_t>(1, (liveI + liveE + maxRender - 1) / maxRender);
    const double dx = sim.getGrid().dx;

    auto makeMapper = [](vtkPoints* pts, vtkUnsignedCharArray* cols, double scale) {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        poly->SetPoints(pts);
        poly->GetPointData()->SetScalars(cols);
        auto mapper = vtkSmartPointer<vtkPointGaussianMapper>::New();
        mapper->SetInputData(poly);
        mapper->SetScaleFactor(scale);   // world units: crisp at any zoom / DPI
        mapper->SetColorModeToDirectScalars();
        mapper->SetScalarModeToUsePointData();
        mapper->EmissiveOff();
        return mapper;
    };

    // Ions: blue beam, red CEX
    {
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
        colors->SetNumberOfComponents(4);
        points->Allocate(static_cast<vtkIdType>(liveI / stride + 16));
        const unsigned char cIon[4] = {0, 122, 255, 235}, cCex[4] = {255, 45, 85, 255};
        size_t k = 0;
        for (size_t i = 0; i < ions.count; i++) {
            if (!ions.alive[i]) continue;
            if (k++ % stride) continue;
            points->InsertNextPoint(ions.x[i], ions.y[i], ions.z[i]);
            colors->InsertNextTypedTuple(ions.species[i] == Species::CEX_Ion ? cCex : cIon);
        }
        particleActor_->SetMapper(makeMapper(points, colors, 0.45 * dx));
    }

    // Electrons: smaller, saturated green dots in their own actor, so they
    // stay visible inside the blue beam without hiding it. (Alpha < 255
    // keeps the splats translucent: an opaque vtkPointGaussianMapper draws
    // hard-edged squares.)
    {
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto colors = vtkSmartPointer<vtkUnsignedCharArray>::New();
        colors->SetNumberOfComponents(4);
        points->Allocate(static_cast<vtkIdType>(liveE / stride + 16));
        const unsigned char cEl[4] = {20, 200, 60, 235};
        size_t k = 0;
        for (size_t i = 0; i < elecs.count; i++) {
            if (!elecs.alive[i]) continue;
            if (k++ % stride) continue;
            points->InsertNextPoint(elecs.x[i], elecs.y[i], elecs.z[i]);
            colors->InsertNextTypedTuple(cEl);
        }
        electronActor_->SetMapper(makeMapper(points, colors, 0.3 * dx));
    }
}

void SimulationView3D::updateSlice(const Grid3D& grid) {
    const std::vector<double>* fieldPtr = &grid.V;
    int fieldId = 0;
    const char* barTitle = "Potential (V)";
    if (showTemperature_) { fieldPtr = &grid.T_map; fieldId = 1; barTitle = "Temperature (K)"; }
    const auto& field = *fieldPtr;

    auto points = vtkSmartPointer<vtkPoints>::New();
    auto scalars = vtkSmartPointer<vtkFloatArray>::New();
    scalars->SetName("field");
    int rows = 0, cols = 0;
    if (slicePlane_ == SlicePlane::XY) {
        int k = static_cast<int>(std::lround(slicePos_ * (grid.nz - 1)));
        rows = grid.ny; cols = grid.nx;
        for (int iy = 0; iy < grid.ny; iy++)
            for (int ix = 0; ix < grid.nx; ix++) {
                points->InsertNextPoint(ix * grid.dx, iy * grid.dy, k * grid.dz);
                scalars->InsertNextValue(float(field[grid.idx(ix, iy, k)]));
            }
    } else if (slicePlane_ == SlicePlane::XZ) {
        int k = static_cast<int>(std::lround(slicePos_ * (grid.ny - 1)));
        rows = grid.nz; cols = grid.nx;
        for (int iz = 0; iz < grid.nz; iz++)
            for (int ix = 0; ix < grid.nx; ix++) {
                points->InsertNextPoint(ix * grid.dx, k * grid.dy, iz * grid.dz);
                scalars->InsertNextValue(float(field[grid.idx(ix, k, iz)]));
            }
    } else {
        int k = static_cast<int>(std::lround(slicePos_ * (grid.nx - 1)));
        rows = grid.nz; cols = grid.ny;
        for (int iz = 0; iz < grid.nz; iz++)
            for (int iy = 0; iy < grid.ny; iy++) {
                points->InsertNextPoint(k * grid.dx, iy * grid.dy, iz * grid.dz);
                scalars->InsertNextValue(float(field[grid.idx(k, iy, iz)]));
            }
    }
    auto cells = vtkSmartPointer<vtkCellArray>::New();
    for (int r = 0; r < rows - 1; r++)
        for (int c = 0; c < cols - 1; c++) {
            vtkIdType q[4] = {r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c};
            cells->InsertNextCell(4, q);
        }
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    poly->SetPoints(points);
    poly->SetPolys(cells);
    poly->GetPointData()->SetScalars(scalars);

    // Colour range: eased towards the current min/max so it does not flicker
    double r[2];
    scalars->GetRange(r);
    if (r[0] == r[1]) r[1] = r[0] + 1.0;
    if (!rangeValid_ || rangeField_ != fieldId) {
        rangeLo_ = r[0]; rangeHi_ = r[1]; rangeValid_ = true; rangeField_ = fieldId;
    } else {
        rangeLo_ += 0.25 * (r[0] - rangeLo_);
        rangeHi_ += 0.25 * (r[1] - rangeHi_);
    }
    lut_->SetRange(rangeLo_, rangeHi_);

    auto mapper = vtkSmartPointer<vtkPolyDataMapper>::New();
    mapper->SetInputData(poly);
    mapper->SetLookupTable(lut_);
    mapper->SetScalarRange(rangeLo_, rangeHi_);
    mapper->InterpolateScalarsBeforeMappingOn();   // smooth colour across cells
    sliceActor_->SetMapper(mapper);
    sliceActor_->GetProperty()->SetOpacity(0.92);
    sliceActor_->GetProperty()->LightingOff();

    // Contour lines (12 levels) on the slice
    auto contour = vtkSmartPointer<vtkContourFilter>::New();
    contour->SetInputData(poly);
    contour->GenerateValues(12, rangeLo_, rangeHi_);
    auto cm = vtkSmartPointer<vtkPolyDataMapper>::New();
    cm->SetInputConnection(contour->GetOutputPort());
    cm->ScalarVisibilityOff();
    contourActor_->SetMapper(cm);
    contourActor_->GetProperty()->SetColor(1, 1, 1);
    contourActor_->GetProperty()->SetOpacity(0.55);
    contourActor_->GetProperty()->SetLineWidth(1.2);
    contourActor_->GetProperty()->LightingOff();
    contourActor_->GetProperty()->RenderLinesAsTubesOff();

    colorBar_->SetTitle(barTitle);
    colorBar_->SetLabelFormat(fieldId == 1 ? "%.0f" : (rangeHi_ - rangeLo_ < 20 ? "%.1f" : "%.0f"));
}

void SimulationView3D::updateFromSimulator(const Simulator3D& sim, const SimParams& params) {
    sim_ = &sim;
    params_ = params;
    refresh();
}

void SimulationView3D::refresh() {
    if (!sim_ || !renderer_) return;
    const Grid3D& grid = sim_->getGrid();
    if (grid.totalCells == 0) { renderWindow()->Render(); return; }

    // Domain outline
    {
        auto outline = vtkSmartPointer<vtkOutlineSource>::New();
        outline->SetBounds(0, grid.Lx, 0, grid.Ly, 0, grid.Lz);
        auto m = vtkSmartPointer<vtkPolyDataMapper>::New();
        m->SetInputConnection(outline->GetOutputPort());
        domainBoxActor_->SetMapper(m);
        domainBoxActor_->GetProperty()->SetColor(0.55, 0.57, 0.62);
        domainBoxActor_->GetProperty()->SetOpacity(0.5);
        domainBoxActor_->GetProperty()->LightingOff();
        domainBoxActor_->SetVisibility(true);
    }

    // Electrodes: rebuild only when the geometry changed
    if (showGrid_) {
        size_t solid = 0;
        for (size_t i = 0; i < grid.totalCells; i++) solid += grid.isBound[i];
        if (geomDirty_ || solid != geomSolidCount_ || geomDims_[0] != grid.nx ||
            geomDims_[1] != grid.ny || geomDims_[2] != grid.nz) {
            buildElectrodeSurface(grid);
            geomSolidCount_ = solid;
            geomDims_[0] = grid.nx; geomDims_[1] = grid.ny; geomDims_[2] = grid.nz;
            geomDirty_ = false;
        }
        colourElectrodes(grid);
        gridActor_->SetVisibility(true);
    } else {
        gridActor_->SetVisibility(false);
    }

    if (showParticles_) updateParticles(*sim_);
    particleActor_->SetVisibility(showParticles_);
    electronActor_->SetVisibility(showParticles_);

    // Damage lives on the electrodes (coloured surface), not on a slice.
    const bool showSlice = showPotential_ || showTemperature_;
    if (showSlice) updateSlice(grid);
    sliceActor_->SetVisibility(showSlice);
    contourActor_->SetVisibility(showSlice);
    colorBar_->SetVisibility(showSlice);

    if (!cameraInitialised_) {
        cameraInitialised_ = true;
        renderer_->ResetCamera();
        setViewIso();
        return;
    }
    renderer_->ResetCameraClippingRange();
    renderWindow()->Render();
}

void SimulationView3D::animateCameraTo(const double pos[3], const double focal[3], const double up[3]) {
    auto* cam = renderer_->GetActiveCamera();
    cam->GetPosition(camFrom_[0]);
    cam->GetFocalPoint(camFrom_[1]);
    cam->GetViewUp(camFrom_[2]);
    for (int j = 0; j < 3; j++) { camTo_[0][j] = pos[j]; camTo_[1][j] = focal[j]; camTo_[2][j] = up[j]; }
    camStep_ = 0;
    camTimer_->start();
}

namespace {
// Domain centre and a viewing distance that frames the whole domain
void frame(const Grid3D& g, double c[3], double& dist) {
    c[0] = g.Lx / 2; c[1] = g.Ly / 2; c[2] = g.Lz / 2;
    double L = std::max({g.Lx, g.Ly, g.Lz, 1e-3});
    dist = 3.1 * L;
}
} // namespace

void SimulationView3D::resetCamera() {
    renderer_->ResetCamera();
    renderWindow()->Render();
}

void SimulationView3D::setViewXY() {
    // Looking down the beam axis (+z), x right, y up
    if (!sim_) { resetCamera(); return; }
    double c[3], d; frame(sim_->getGrid(), c, d);
    double pos[3] = {c[0], c[1], c[2] - d}, up[3] = {0, 1, 0};
    animateCameraTo(pos, c, up);
}

void SimulationView3D::setViewXZ() {
    // Side view: beam (z) left -> right, x up
    if (!sim_) { resetCamera(); return; }
    double c[3], d; frame(sim_->getGrid(), c, d);
    double pos[3] = {c[0], c[1] + d, c[2]}, up[3] = {1, 0, 0};   // +z to the right
    animateCameraTo(pos, c, up);
}

void SimulationView3D::setViewIso() {
    // 3D view from upstream-left-above, beam running away to the right
    if (!sim_) { resetCamera(); return; }
    double c[3], d; frame(sim_->getGrid(), c, d);
    const double dir[3] = {0.55, -0.62, -0.56};
    double n = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    double pos[3] = {c[0] + d * dir[0] / n, c[1] + d * dir[1] / n, c[2] + d * dir[2] / n};
    double up[3] = {-1, 0, 0};   // with this up vector +z (beam) points right
    animateCameraTo(pos, c, up);
}

#else // No VTK fallback

SimulationView3D::SimulationView3D(QWidget* parent)
    : QOpenGLWidget(parent) {}

void SimulationView3D::updateFromSimulator(const Simulator3D& sim,
                                            const SimParams&) {
    lastSim_ = &sim;
    update();
}

void SimulationView3D::resetCamera() { update(); }
void SimulationView3D::setViewXY() { update(); }
void SimulationView3D::setViewXZ() { update(); }
void SimulationView3D::setViewIso() { update(); }

void SimulationView3D::initializeGL() {
    // Basic OpenGL setup
}

void SimulationView3D::paintGL() {
    glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void SimulationView3D::resizeGL(int w, int h) {
    glViewport(0, 0, w, h);
}

#endif

} // namespace BEMCS

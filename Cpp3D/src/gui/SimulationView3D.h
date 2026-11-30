#pragma once

#include "core/Simulator3D.h"

#ifdef USE_VTK
#include <QVTKOpenGLNativeWidget.h>
#include <vtkSmartPointer.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkActor.h>
#include <vtkScalarBarActor.h>
#include <vtkLookupTable.h>
#include <vtkPlane.h>
#include <vtkObject.h>
#include <vtkTextActor.h>
#else
#include <QOpenGLWidget>
#endif

#include <QWidget>
#include <QTimer>

namespace BEMCS {

// ============================================================================
// 3D Visualization Widget using VTK (or fallback OpenGL)
//
// Renders:
// - Grid geometry (boundary cells as transparent surface)
// - Particles (ions = blue, CEX = red, electrons = green)
// - Potential field (color-mapped slice or isosurface)
// - Temperature field on grid surfaces
// - Damage/erosion map
// ============================================================================

#ifdef USE_VTK



class SimulationView3D : public QVTKOpenGLNativeWidget {
    Q_OBJECT
public:
    explicit SimulationView3D(QWidget* parent = nullptr);

    // Update visualization from current sim state (the simulator must
    // outlive the view; it is kept to redraw when display options change).
    void updateFromSimulator(const Simulator3D& sim, const SimParams& params);

    // Camera presets (animated)
    void resetCamera();
    void setViewXY();  // looking down the beam axis
    void setViewXZ();  // side view, beam left -> right
    void setViewIso(); // 3D view
    // Half-section through the aperture axis seen slightly from downstream:
    // shows the aperture barrels and the accel grid's downstream face.
    void setViewSection();

    // Heat-map mode: colour the electrode surface by a field, with its own
    // auto-ranged colour bar and a status line. Damage is shown on a log
    // scale relative to the current peak (it starts at ~1e-16 and grows by
    // orders of magnitude); temperature as the rise above ambient.
    enum class SurfaceField { None, Damage, TemperatureRise };
    void setSurfaceField(SurfaceField f) { surfaceField_ = f; refresh(); }

    // Display toggles (redraw immediately)
    void setShowParticles(bool show) { showParticles_ = show; refresh(); }
    void setShowPotential(bool show) { showPotential_ = show; refresh(); }
    void setShowTemperature(bool show) { showTemperature_ = show; refresh(); }
    void setShowDamage(bool show) { showDamage_ = show; refresh(); }
    void setShowGrid(bool show) { showGrid_ = show; refresh(); }

    enum class SlicePlane { XY, XZ, YZ };
    void setSlicePlane(SlicePlane plane) { slicePlane_ = plane; refresh(); }
    void setSlicePosition(double pos) { slicePos_ = pos; refresh(); }

    // Cut plane: show only the far half of the electrodes (capped section)
    void setCutPlaneEnabled(bool enabled) { cutPlaneEnabled_ = enabled; geomDirty_ = true; refresh(); }
    enum class CutAxis { X, Y, Z };
    void setCutAxis(CutAxis axis) { cutAxis_ = axis; geomDirty_ = true; refresh(); }

    // Force the electrode surface to be rebuilt on the next update
    // (call after a new domain is built).
    void markGeometryDirty() { geomDirty_ = true; }

private:
    void setupPipeline();
    void refresh();
    void buildElectrodeSurface(const Grid3D& grid);
    void colourElectrodes(const Grid3D& grid);
    void updateInfoText(const Grid3D& grid);
    void updateParticles(const Simulator3D& sim);
    void updateSlice(const Grid3D& grid);
    void animateCameraTo(const double pos[3], const double focal[3], const double up[3]);

    const Simulator3D* sim_ = nullptr;
    SimParams params_;

    vtkSmartPointer<vtkRenderer> renderer_;

    vtkSmartPointer<vtkActor> gridActor_;       // smoothed electrode surface
    vtkSmartPointer<vtkPolyData> gridSurface_;
    vtkSmartPointer<vtkActor> domainBoxActor_;
    vtkSmartPointer<vtkActor> particleActor_;   // ions (beam + CEX)
    vtkSmartPointer<vtkActor> electronActor_;   // electrons, drawn on top
    vtkSmartPointer<vtkActor> sliceActor_;
    vtkSmartPointer<vtkActor> contourActor_;
    vtkSmartPointer<vtkScalarBarActor> colorBar_;
    vtkSmartPointer<vtkLookupTable> lut_;
    vtkSmartPointer<vtkLookupTable> damageLut_;
    vtkSmartPointer<vtkLookupTable> heatLut_;   // electrode temperature rise
    vtkSmartPointer<vtkScalarBarActor> surfBar_; // colour bar of the surface field
    vtkSmartPointer<vtkTextActor> infoText_;     // heat-map status line
    double surfPeak_ = 0.0;                      // peak of the shown surface field
    vtkSmartPointer<vtkObject> orientation_;    // vtkOrientationMarkerWidget

    // Geometry signature: rebuild the electrode surface only when it changes
    bool geomDirty_ = true;
    size_t geomSolidCount_ = 0;
    int geomDims_[3] = {0, 0, 0};
    bool cameraInitialised_ = false;

    // Colour range smoothing for the slice (avoids frame-to-frame flicker)
    double rangeLo_ = 0.0, rangeHi_ = 1.0;
    bool rangeValid_ = false;
    int rangeField_ = -1;

    // Camera animation
    QTimer* camTimer_ = nullptr;
    int camStep_ = 0;
    double camFrom_[3][3] = {};
    double camTo_[3][3] = {};

    bool showParticles_ = true;
    bool showPotential_ = true;
    bool showTemperature_ = false;
    bool showDamage_ = false;
    bool showGrid_ = true;
    SurfaceField surfaceField_ = SurfaceField::None;
    bool cutPlaneEnabled_ = false;
    CutAxis cutAxis_ = CutAxis::X;

    SlicePlane slicePlane_ = SlicePlane::XZ;   // along the beam axis
    double slicePos_ = 0.5; // Normalized [0,1]
};

#else

// Fallback: simple OpenGL widget
class SimulationView3D : public QOpenGLWidget {
    Q_OBJECT
public:
    explicit SimulationView3D(QWidget* parent = nullptr);
    void updateFromSimulator(const Simulator3D& sim, const SimParams& params);
    void resetCamera();
    void setViewXY();
    void setViewXZ();
    void setViewIso();
    void setViewSection() {}
    enum class SurfaceField { None, Damage, TemperatureRise };
    void setSurfaceField(SurfaceField) {}
    void setShowParticles(bool) {}
    void setShowPotential(bool) {}
    void setShowTemperature(bool) {}
    void setShowDamage(bool) {}
    void setShowGrid(bool) {}

    enum class SlicePlane { XY, XZ, YZ };
    void setSlicePlane(SlicePlane) {}
    void setSlicePosition(double) {}

    void setCutPlaneEnabled(bool) {}
    enum class CutAxis { X, Y, Z };
    void setCutAxis(CutAxis) {}

protected:
    void initializeGL() override;
    void paintGL() override;
    void resizeGL(int w, int h) override;

private:
    const Simulator3D* lastSim_ = nullptr;
};

#endif

} // namespace BEMCS

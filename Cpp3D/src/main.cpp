// ============================================================================
// PYBEMCS-3D: 3D Particle-In-Cell Beam Extraction & Monte Carlo Simulation
//
// A full 3D extension of the PYBEMCS code for studying beam extraction
// and sputtering/erosion physics in ion thruster grids.
//
// Features:
//   - 3D PIC solver with Boris particle pusher
//   - Conjugate Gradient Poisson solver with Boltzmann electrons
//   - CEX collisions, sputtering/erosion, thermal conduction
//   - STEP file geometry import via OpenCASCADE
//   - Interactive Qt6 GUI with VTK 3D visualization
//   - OpenMP parallel acceleration
//
// Dr. Bharat Singh Rawat
// ============================================================================

#include "gui/MainWindow.h"
#include "gui/Theme.h"
#include "gui/AboutDialog.h"
#include <QApplication>
#include <QSurfaceFormat>
#include <QTimer>

#ifdef USE_VTK
#include <QVTKOpenGLNativeWidget.h>
#include <vtkOpenGLRenderWindow.h>
#endif

int main(int argc, char* argv[]) {
#ifdef USE_VTK
    // VTK requires this before QApplication. 8x MSAA for smooth edges
    // (FXAA is added per renderer as well).
    // The Qt surface itself must not be multisampled (a multisampled default
    // framebuffer stops QVTKOpenGLNativeWidget from rendering on Mesa);
    // VTK multisamples its own render target and adds FXAA instead.
    const int msaa = qEnvironmentVariableIsSet("BEMCS_MSAA") ? qEnvironmentVariableIntValue("BEMCS_MSAA") : 8;
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    vtkOpenGLRenderWindow::SetGlobalMaximumNumberOfMultiSamples(msaa);
#endif

    QApplication::setHighDpiScaleFactorRoundingPolicy(
        Qt::HighDpiScaleFactorRoundingPolicy::PassThrough);
    QApplication app(argc, argv);
    app.setApplicationName("PYBEMCS-3D");
#ifndef PYBEMCS_VERSION
#define PYBEMCS_VERSION "dev"
#endif
    app.setApplicationVersion(PYBEMCS_VERSION);
    app.setOrganizationName("Dr. Bharat Singh Rawat");
    app.setWindowIcon(BEMCS::pybemcsAppIcon());
    app.setDesktopFileName("pybemcs3d");

    BEMCS::Theme::apply(app);

    BEMCS::MainWindow window;
    window.resize(1500, 920);
    window.show();

    // --screenshot FILE [STEPS]: build the default domain, run, save, quit
    const QStringList args = app.arguments();
    const int si = args.indexOf("--screenshot");
    if (si >= 0 && si + 1 < args.size()) {
        const QString path = args[si + 1];
        const int steps = (si + 2 < args.size()) ? args[si + 2].toInt() : 300;
        QTimer::singleShot(800, &window, [&window, path, steps]() {
            window.runDemoAndScreenshot(path, steps);
        });
    }

    return app.exec();
}

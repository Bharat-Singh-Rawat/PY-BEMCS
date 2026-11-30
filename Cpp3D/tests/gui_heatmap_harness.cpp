// GUI harness: builds the real MainWindow, runs the default case through the
// same refreshViews() path the worker thread uses, and saves the sputtering /
// thermal / erosion docks to PNG at chosen steps. Not part of the app.
//
//   gui_heatmap_harness OUTDIR STEP1 [STEP2 ...] [--accel F] [--erosion-only]
//
// Built only with -DBUILD_GUI_HARNESS=ON.
#include "gui/MainWindow.h"
#include "gui/Theme.h"
#include <QApplication>
#include <QDir>
#include <QSurfaceFormat>
#include <QTimer>
#include <QThread>
#include <algorithm>
#include <cstdio>
#ifdef USE_VTK
#include <QVTKOpenGLNativeWidget.h>
#include <vtkOpenGLRenderWindow.h>
#include <vtkRendererCollection.h>
#include <vtkRenderer.h>
#include <vtkCamera.h>
#endif

namespace BEMCS {
class HeatmapHarness {
public:
    static void run(MainWindow& w, const QString& dir, QList<int> steps, double accel, bool erosionOnly) {
        QDir().mkpath(dir);
        // The window is on a real display: ignore stray mouse/keyboard input
        // so a click on it cannot move the cameras during the capture.
        for (QWidget* v : {static_cast<QWidget*>(w.view3D_), static_cast<QWidget*>(w.sputterView_),
                           static_cast<QWidget*>(w.thermalView_)})
            v->setAttribute(Qt::WA_TransparentForMouseEvents);
        w.onBuildDomain();
        std::sort(steps.begin(), steps.end());
        const int batch = w.controlPanel_->stepsPerFrame();
        for (int target : steps) {
            while (w.simulator_.getIteration() < target) {
                w.currentParams_ = w.paramsFromPanel();
                if (accel > 0) w.currentParams_.accelFactor = accel;
                if (erosionOnly) w.currentParams_.simMode = SimParams::Erosion;
                const int n = std::min(batch, target - w.simulator_.getIteration());
                for (int i = 0; i < n; i++) w.simulator_.step(w.currentParams_);
                w.refreshViews();               // same call as onBatchFinished
                QApplication::processEvents();
            }
            const Grid3D& g = w.simulator_.getGrid();
            double maxD = 0, maxT = 0;
            size_t dmgCells = 0, removed = 0;
            for (size_t i = 0; i < g.totalCells; i++) {
                maxD = std::max(maxD, g.damage[i]);
                dmgCells += g.damage[i] > 0;
                maxT = std::max(maxT, g.T_map[i]);
            }
            for (size_t k = 0; k < g.originalGridMasks.size(); k++)
                for (size_t i = 0; i < g.totalCells; i++)
                    removed += g.originalGridMasks[k][i] && !g.isBound[i];
            std::printf("step %d accel %g: max damage %.3e (%zu cells >0, %zu removed), "
                        "max T %.6f K (dT %.3e K)\n",
                        w.simulator_.getIteration(), w.currentParams_.accelFactor, maxD,
                        dmgCells, removed, maxT, maxT - 300.0);
            std::fflush(stdout);
            auto shot = [&](QDockWidget* dock, QWidget* view, const char* name) {
                dock->raise();
                for (int i = 0; i < 20; i++) { QApplication::processEvents(); QThread::msleep(40); }
                QImage img;
#ifdef USE_VTK
                if (auto* gl = qobject_cast<QOpenGLWidget*>(view)) img = gl->grabFramebuffer();
                else
#endif
                    img = view->grab().toImage();
                img.save(QString("%1/%2_step%3.png").arg(dir, name).arg(target));
            };
            for (auto* v : {w.sputterView_, w.thermalView_}) {
                double* cp = v->renderWindow()->GetRenderers()->GetFirstRenderer()->GetActiveCamera()->GetPosition();
                std::printf("  camera %s: %.2f %.2f %.2f\n", v == w.sputterView_ ? "sputter" : "thermal", cp[0], cp[1], cp[2]);
            }
            shot(w.sputterDock_, w.sputterView_, "sputter");
            if (!erosionOnly) shot(w.thermalDock_, w.thermalView_, "thermal");
            shot(w.erosionDock_, w.erosionMap_, "erosion");
            w.sputterDock_->raise();
        }
        QApplication::quit();
    }
};
} // namespace BEMCS

int main(int argc, char* argv[]) {
#ifdef USE_VTK
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    vtkOpenGLRenderWindow::SetGlobalMaximumNumberOfMultiSamples(0);
#endif
    QApplication app(argc, argv);
    BEMCS::Theme::apply(app);
    const QStringList a = app.arguments();
    if (a.size() < 3) { std::fprintf(stderr, "usage: %s OUTDIR STEP... [--accel F]\n", argv[0]); return 2; }
    QList<int> steps;
    double accel = -1;
    bool erosionOnly = false;
    for (int i = 2; i < a.size(); i++) {
        if (a[i] == "--accel" && i + 1 < a.size()) accel = a[++i].toDouble();
        else if (a[i] == "--erosion-only") erosionOnly = true;
        else steps << a[i].toInt();
    }
    BEMCS::MainWindow w;
    w.resize(1500, 920);
    w.show();
    QTimer::singleShot(800, &w, [&]() { BEMCS::HeatmapHarness::run(w, a[1], steps, accel, erosionOnly); });
    return app.exec();
}

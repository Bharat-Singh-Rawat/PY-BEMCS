// ============================================================================
// GUI harness (developer tool, built with -DBUILD_GUI_HARNESS=ON)
//
// Drives the real MainWindow / ControlPanel the way a user would: picks the
// neutralizer mode in the combo, clicks Build Domain and Start, and saves
// the main 3D view to PNG when the run passes the requested iterations.
//
//   bemcs_gui_harness OUT_DIR [MODE] [ITER1,ITER2,...] [VIEW]
//     MODE  neutralizer combo index: 0 Off, 1 Match beam current, 2 Fixed
//     VIEW  iso (default, as the app opens), xz, or xy
// Writes OUT_DIR/frame_<iter>.png and prints the log window at the end.
// ============================================================================
#include "gui/MainWindow.h"
#include "gui/Theme.h"
#include "gui/SimulationThread.h"
#include "gui/SimulationView3D.h"
#include "gui/ControlPanel.h"

#include <QApplication>
#include <QComboBox>
#include <QDir>
#include <QLabel>
#include <QPushButton>
#include <QSurfaceFormat>
#include <QTextEdit>
#include <QTimer>
#include <QRegularExpression>
#include <cstdio>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkOpenGLRenderWindow.h>

using namespace BEMCS;

template <class T>
static T* findByText(QWidget* root, const QString& text) {
    for (auto* w : root->findChildren<T*>())
        if (w->text() == text) return w;
    return nullptr;
}

int main(int argc, char* argv[]) {
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    vtkOpenGLRenderWindow::SetGlobalMaximumNumberOfMultiSamples(0);
    QApplication app(argc, argv);
    Theme::apply(app);

    const QStringList args = app.arguments();
    if (args.size() < 2) {
        std::fprintf(stderr, "usage: %s OUT_DIR [MODE] [ITERS] [VIEW]\n", argv[0]);
        return 2;
    }
    const QString outDir = args[1];
    const int mode = args.size() > 2 ? args[2].toInt() : 1;
    QList<int> iters = {100, 300, 500, 800};
    if (args.size() > 3) {
        iters.clear();
        for (const auto& s : args[3].split(',')) iters << s.toInt();
    }
    const QString view = args.size() > 4 ? args[4] : "iso";
    QDir().mkpath(outDir);

    MainWindow window;
    window.resize(1500, 920);
    window.show();

    auto* panel = window.findChild<ControlPanel*>();
    auto* thread = window.findChild<SimulationThread*>();
    // The main 3D view is the one in the central widget (others are docks)
    SimulationView3D* view3D = nullptr;
    for (auto* v : window.findChildren<SimulationView3D*>())
        if (window.centralWidget()->isAncestorOf(v)) view3D = v;
    QComboBox* neutCombo = nullptr;
    for (auto* c : panel->findChildren<QComboBox*>())
        if (c->findText("Match beam current") >= 0) neutCombo = c;
    auto* btnBuild = findByText<QPushButton>(panel, "Build Domain");
    auto* btnStart = findByText<QPushButton>(panel, "Start");
    if (!panel || !thread || !view3D || !neutCombo || !btnBuild || !btnStart) {
        std::fprintf(stderr, "harness: GUI element not found\n");
        return 1;
    }

    QLabel* lblIter = nullptr;
    for (auto* l : panel->findChildren<QLabel*>())
        if (l->text().startsWith("Iteration")) lblIter = l;

    int next = 0;
    bool done = false;
    QObject::connect(thread, &SimulationThread::batchFinished, &window, [&](double) {
        // Runs after MainWindow::onBatchFinished (connected first), which has
        // drawn this batch.
        if (done) return;
        const int it = lblIter ? lblIter->text().section(':', 1).trimmed().toInt() : 0;
        while (next < iters.size() && it >= iters[next]) {
            QImage img = view3D->grabFramebuffer();
            const QString path = QString("%1/frame_%2.png").arg(outDir).arg(iters[next], 5, 10, QChar('0'));
            img.save(path);
            std::printf("saved %s (iteration %d)\n", qPrintable(path), it);
            std::fflush(stdout);
            next++;
        }
        if (next >= iters.size()) {
            done = true;
            btnStart->click();   // pause
            if (auto* log = window.findChild<QTextEdit*>())
                std::printf("---- log ----\n%s\n", qPrintable(log->toPlainText()));
            QTimer::singleShot(200, &app, &QApplication::quit);
        }
    }, Qt::QueuedConnection);

    QTimer::singleShot(500, &window, [&]() {
        neutCombo->setCurrentIndex(mode);
        btnBuild->click();
        if (view == "xz") view3D->setViewXZ();
        else if (view == "xy") view3D->setViewXY();
        // Let the camera animation settle before starting
        QTimer::singleShot(1500, &window, [&]() { btnStart->click(); });
    });

    return app.exec();
}

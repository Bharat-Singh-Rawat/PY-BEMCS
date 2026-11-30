#include "gui/MainWindow.h"
#include "gui/MeshingDialog.h"
#include "gui/GeometryImportDialog.h"
#include "gui/AboutDialog.h"
#include <QToolButton>
#include "geometry/CadDomain.h"

#include <QHBoxLayout>
#include <QMenuBar>
#include <QStatusBar>
#include <QMessageBox>
#include <QFileDialog>
#include <QApplication>
#include <QTimer>
#include <QPainter>
#include <QOpenGLWidget>
#include <QAction>
#include <QTime>
#include <QMutexLocker>
#include <map>
#include <fstream>
#include <cmath>
#include "core/Constants.h"

#ifdef USE_VTK
#include <vtkWindowToImageFilter.h>
#include <vtkRenderWindow.h>
#endif

namespace BEMCS {

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("PYBEMCS-3D  —  3D Beam Extraction & Monte Carlo Simulation");
    setGeometry(20, 30, 1600, 900);

    // ── Central layout: [ControlPanel | 3D View] ──────────────────────
    auto central = new QWidget();
    setCentralWidget(central);
    auto mainLay = new QHBoxLayout(central);

    controlPanel_ = new ControlPanel();
    view3D_ = new SimulationView3D();

    mainLay->addWidget(controlPanel_);
    mainLay->addWidget(view3D_, 1); // Stretch factor for 3D view

    // ── Connect signals ────────────────────────────────────────────────
    connect(controlPanel_, &ControlPanel::buildDomainRequested,
            this, &MainWindow::onBuildDomain);
    connect(controlPanel_, &ControlPanel::startStopToggled,
            this, &MainWindow::onStartStop);
    connect(controlPanel_, &ControlPanel::importGeometryRequested,
            this, &MainWindow::onImportGeometry);
    connect(controlPanel_, &ControlPanel::meshSettingsRequested,
            this, &MainWindow::onMeshSettings);
    connect(controlPanel_, &ControlPanel::resetRequested,
            this, &MainWindow::onReset);
    connect(controlPanel_, &ControlPanel::exportDataRequested,
            this, &MainWindow::onExportData);

    // View controls
    connect(controlPanel_, &ControlPanel::viewXYRequested,
            view3D_, &SimulationView3D::setViewXY);
    connect(controlPanel_, &ControlPanel::viewXZRequested,
            view3D_, &SimulationView3D::setViewXZ);
    connect(controlPanel_, &ControlPanel::viewIsoRequested,
            view3D_, &SimulationView3D::setViewIso);
    connect(controlPanel_, &ControlPanel::showParticlesChanged,
            view3D_, &SimulationView3D::setShowParticles);
    connect(controlPanel_, &ControlPanel::showPotentialChanged,
            view3D_, &SimulationView3D::setShowPotential);
    connect(controlPanel_, &ControlPanel::showTemperatureChanged,
            view3D_, &SimulationView3D::setShowTemperature);
    connect(controlPanel_, &ControlPanel::showDamageChanged,
            view3D_, &SimulationView3D::setShowDamage);

    connect(controlPanel_, &ControlPanel::slicePlaneChanged,
            [this](int idx) {
                view3D_->setSlicePlane(
                    static_cast<SimulationView3D::SlicePlane>(idx));
            });
    connect(controlPanel_, &ControlPanel::slicePositionChanged,
            view3D_, &SimulationView3D::setSlicePosition);
    connect(controlPanel_, &ControlPanel::cutPlaneToggled,
            [this](bool on) {
                // The heat-map docks keep their own fixed half-section.
                view3D_->setCutPlaneEnabled(on);
            });
    connect(controlPanel_, &ControlPanel::cutAxisChanged,
            [this](int idx) {
                auto axis = static_cast<SimulationView3D::CutAxis>(idx);
                view3D_->setCutAxis(axis);
            });

    // ── Simulation worker thread ───────────────────────────────────────
    simThread_ = new SimulationThread(simulator_, this);
    connect(simThread_, &SimulationThread::batchFinished,
            this, &MainWindow::onBatchFinished);
    connect(simThread_, &SimulationThread::simulationError,
            this, &MainWindow::onSimulationError);

    setupMenuBar();
    createStatusBar();
    setupLogWindow();
    setupContourDocks();

    logMessage("PYBEMCS-3D initialized. Ready.");
}

MainWindow::~MainWindow() {
    simThread_->stopAndWait();
}

void MainWindow::stopSimulation() {
    simThread_->stopAndWait();
    controlPanel_->setRunning(false);
}

void MainWindow::setupMenuBar() {
    auto menubar = menuBar();

    auto fileMenu = menubar->addMenu("&File");
    fileMenu->addAction("Import STEP...", this, &MainWindow::onImportGeometry);
    fileMenu->addAction("Export Data...", this, &MainWindow::onExportData);
    fileMenu->addSeparator();
    gifRecordAction_ = fileMenu->addAction("Record GIF", this,
                                            &MainWindow::onToggleGifRecording,
                                            QKeySequence("Ctrl+G"));
    gifRecordAction_->setCheckable(true);
    fileMenu->addAction("Save GIF...", this, &MainWindow::onSaveGif,
                         QKeySequence("Ctrl+Shift+G"));
    fileMenu->addSeparator();
    fileMenu->addAction("E&xit", qApp, &QApplication::quit, QKeySequence::Quit);

    auto simMenu = menubar->addMenu("&Simulation");
    simMenu->addAction("Build Domain", this, &MainWindow::onBuildDomain,
                        QKeySequence("Ctrl+B"));
    simMenu->addAction("Reset", this, &MainWindow::onReset, QKeySequence("Ctrl+R"));

    auto meshMenu = menubar->addMenu("&Mesh");
    meshMenu->addAction("Meshing Options...", this, &MainWindow::onMeshSettings);

    auto viewMenu = menubar->addMenu("&View");
    auto cutAction = viewMenu->addAction("Cut Plane (Half Section)");
    cutAction->setCheckable(true);
    connect(cutAction, &QAction::toggled, [this](bool on) {
        view3D_->setCutPlaneEnabled(on);   // heat-map docks stay sectioned
        logMessage(on ? "Cut plane enabled" : "Cut plane disabled");
    });
    auto cutXAction = viewMenu->addAction("Cut Along X");
    connect(cutXAction, &QAction::triggered, [this]() {
        view3D_->setCutAxis(SimulationView3D::CutAxis::X);
    });
    auto cutYAction = viewMenu->addAction("Cut Along Y");
    connect(cutYAction, &QAction::triggered, [this]() {
        view3D_->setCutAxis(SimulationView3D::CutAxis::Y);
    });
    auto cutZAction = viewMenu->addAction("Cut Along Z");
    connect(cutZAction, &QAction::triggered, [this]() {
        view3D_->setCutAxis(SimulationView3D::CutAxis::Z);
    });
    viewMenu->addSeparator();
    viewMenu->addAction("Show Log Window", [this]() { logDock_->show(); });
    viewMenu->addAction("Show Sputtering Map", [this]() { sputterDock_->show(); });
    viewMenu->addAction("Show Thermal Map", [this]() { thermalDock_->show(); });
    viewMenu->addAction("Show Erosion Map", [this]() { erosionDock_->show(); });

    auto helpMenu = menubar->addMenu("&Help");
    helpMenu->addAction("About PYBEMCS-3D…", this, [this]() {
        AboutDialog(this).exec();
    });

    // PY-BEMCS logo in the menu bar's right corner; click for About
    auto* logoBtn = new QToolButton(menubar);
    const QPixmap logo = pybemcsLogo();
    if (!logo.isNull()) {
        const int h = std::max(18, menubar->sizeHint().height() - 6);
        logoBtn->setIcon(QIcon(logo.scaledToHeight(h * 2, Qt::SmoothTransformation)));
        logoBtn->setIconSize(QSize(h * logo.width() / logo.height(), h));
    }
    logoBtn->setText("PY-BEMCS");
    logoBtn->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
    logoBtn->setAutoRaise(true);
    logoBtn->setCursor(Qt::PointingHandCursor);
    logoBtn->setToolTip("About PYBEMCS-3D");
    logoBtn->setStyleSheet("QToolButton { font-weight: 600; padding: 1px 6px; }");
    connect(logoBtn, &QToolButton::clicked, this, [this]() { AboutDialog(this).exec(); });
    menubar->setCornerWidget(logoBtn, Qt::TopRightCorner);
}

void MainWindow::createStatusBar() {
    statusBar()->showMessage("Ready. Build domain to begin.");
}

void MainWindow::setupLogWindow() {
    logDock_ = new QDockWidget("Process Log", this);
    logDock_->setAllowedAreas(Qt::BottomDockWidgetArea | Qt::TopDockWidgetArea);

    logWindow_ = new QTextEdit();
    logWindow_->setReadOnly(true);
    logWindow_->setMaximumHeight(180);
    logWindow_->setObjectName("log");   // styled by Theme

    logDock_->setWidget(logWindow_);
    addDockWidget(Qt::BottomDockWidgetArea, logDock_);
}

void MainWindow::setupContourDocks() {
    // Sputtering contour map dock
    sputterDock_ = new QDockWidget("Sputtering / Damage Map", this);
    sputterView_ = new SimulationView3D();
    // Electrodes coloured by sputter damage (log scale relative to the peak),
    // cut through the aperture axis so the barrels and downstream face show.
    sputterView_->setShowGrid(true);
    sputterView_->setShowParticles(false);
    sputterView_->setShowPotential(false);
    sputterView_->setCutAxis(SimulationView3D::CutAxis::Y);
    sputterView_->setCutPlaneEnabled(true);
    sputterView_->setSurfaceField(SimulationView3D::SurfaceField::Damage);
    sputterDock_->setWidget(sputterView_);
    addDockWidget(Qt::RightDockWidgetArea, sputterDock_);
    sputterDock_->setMinimumWidth(350);

    // Thermal contour map dock
    thermalDock_ = new QDockWidget("Temperature Map", this);
    thermalView_ = new SimulationView3D();
    // Electrodes coloured by their temperature rise (auto-ranged). The grid
    // temperature only lives in the metal, so a slice through the vacuum
    // would just show ambient.
    thermalView_->setShowGrid(true);
    thermalView_->setShowParticles(false);
    thermalView_->setShowPotential(false);
    thermalView_->setCutAxis(SimulationView3D::CutAxis::Y);
    thermalView_->setCutPlaneEnabled(true);
    thermalView_->setSurfaceField(SimulationView3D::SurfaceField::TemperatureRise);
    thermalDock_->setWidget(thermalView_);
    addDockWidget(Qt::RightDockWidgetArea, thermalDock_);
    thermalDock_->setMinimumWidth(350);

    // Erosion map dock — 2D heat-map of groove depth on the accel grid
    erosionDock_ = new QDockWidget("Erosion Map (Accel, Downstream)", this);
    erosionMap_ = new ErosionMapWidget();
    erosionDock_->setWidget(erosionMap_);
    addDockWidget(Qt::RightDockWidgetArea, erosionDock_);
    erosionDock_->setMinimumWidth(360);

    // Stack all three contour docks
    tabifyDockWidget(sputterDock_, thermalDock_);
    tabifyDockWidget(sputterDock_, erosionDock_);
    sputterDock_->raise();
}

void MainWindow::logMessage(const QString& msg) {
    if (!logWindow_) return;
    QString timestamp = QTime::currentTime().toString("HH:mm:ss");
    logWindow_->append(QString("[%1] %2").arg(timestamp, msg));
}

void MainWindow::onBuildDomain() {
    stopSimulation();
    currentParams_ = paramsFromPanel();

    logMessage("Building 3D domain...");
    statusBar()->showMessage("Building 3D domain...");
    QApplication::processEvents();

    if (!importedGeometry_.empty()) {
        if (!buildDomainFromImport()) return;
    } else {
        // Build from built-in grid parameters
        cadDomainActive_ = false;
        currentParams_ = paramsFromPanel();
        simulator_.buildDomain(currentParams_);
    }

    // New geometry: rebuild the electrode surfaces and frame the domain
    for (auto* v : {view3D_, sputterView_, thermalView_}) {
        v->markGeometryDirty();
        v->updateFromSimulator(simulator_, currentParams_);
    }
    view3D_->setViewIso();
    sputterView_->setViewSection();
    thermalView_->setViewSection();

    // Reset erosion map (no erosion has occurred yet after a fresh build)
    erosionMap_->clear();

    auto stats = meshGen_.getStats(simulator_.getGrid());
    QString msg = QString("Domain built: %1x%2x%3 cells (%4 total, %5 boundary)")
            .arg(simulator_.getGrid().nx)
            .arg(simulator_.getGrid().ny)
            .arg(simulator_.getGrid().nz)
            .arg(stats.numVertices)
            .arg(stats.numTriangles);
    statusBar()->showMessage(msg);
    logMessage(msg);

    if (currentParams_.neutralizerOn()) {
        const auto np = Simulator3D::resolveNeutralizer(currentParams_, simulator_.getGrid());
        const double s = currentParams_.dimScaleFactor > 0.0 ? currentParams_.dimScaleFactor : 1.0;
        const QString rate = currentParams_.neutCurrentBalance
                                 ? QString("emitting the extracted beam current")
                                 : QString("%1 e-/step").arg(currentParams_.neutRate);
        QString where;
        if (currentParams_.neutX_mm <= 0.0)
            where = "along the beam downstream of the grids";
        else if (currentParams_.neutR_mm <= 0.0)
            where = QString("at z = %1 mm, into the beam").arg(np.z_mm * s, 0, 'f', 2);
        else
            where = QString("at z = %1 mm, r = %2 mm")
                        .arg(np.z_mm * s, 0, 'f', 2).arg(np.r_mm * s, 0, 'f', 2);
        logMessage(QString("Neutralizer: %1 %2; downstream boundary floating, plume fluid off")
                       .arg(rate, where));
        if (!np.warning.empty())
            logMessage("WARNING: " + QString::fromStdString(np.warning));
    }
}

SimParams MainWindow::paramsFromPanel() const {
    SimParams p = controlPanel_->getParams();
    if (cadDomainActive_) {
        const SimParams& g = cadGeometry_;
        p.Lx = g.Lx; p.Ly = g.Ly; p.Lz = g.Lz;
        p.dx = g.dx; p.dy = g.dy; p.dz = g.dz;
        p.firstGridZ_mm = g.firstGridZ_mm;
        p.grids = g.grids;
        p.injectFullCrossSection = g.injectFullCrossSection;
        p.injectBox = g.injectBox;
        p.injectX0 = g.injectX0; p.injectX1 = g.injectX1;
        p.injectY0 = g.injectY0; p.injectY1 = g.injectY1;
    }
    return p;
}

bool MainWindow::buildDomainFromImport() {
    SimParams p = controlPanel_->getParams();
    if (p.dimScaleFactor != 1.0) {
        QMessageBox::warning(this, "CAD Import",
            "Dimensional scaling is not supported for imported geometry.\n"
            "Set the scale factor to 1 (physical size) and build again.");
        statusBar()->showMessage("Build cancelled.");
        return false;
    }

    CadDomainOptions opt;
    opt.bodyVoltage = importedBodyVoltages_;
    for (const auto& w : importedWarnings_) logMessage("Warning: " + w);
    opt.hasEmitter = importedHasEmitter_;
    opt.emitLo = importedEmitLo_;
    opt.emitHi = importedEmitHi_;
    opt.cellSize_mm = meshSettings_.autoSize ? 0.0 : meshSettings_.cellSize_mm;
    opt.maxCells = meshSettings_.maxCells;
    if (importedSection_) {
        opt.useBox = true;
        opt.boxX0 = importedBox_[0]; opt.boxX1 = importedBox_[1];
        opt.boxY0 = importedBox_[2]; opt.boxY1 = importedBox_[3];
    }

    CadDomain dom;
    std::string err;
    if (!buildCadDomain(importedGeometry_, opt, p, dom, err)) {
        QMessageBox::warning(this, "CAD Import", QString::fromStdString(err));
        statusBar()->showMessage("Build from CAD failed.");
        logMessage("Build from CAD failed: " + QString::fromStdString(err));
        return false;
    }

    simulator_.buildDomainFromMasks(p, dom.masks, dom.voltages);
    currentParams_ = p;
    cadGeometry_ = p;
    cadDomainActive_ = true;

    if (dom.mirroredZ)
        logMessage("Emitter is downstream of the electrodes: geometry mirrored in z "
                   "so the beam travels along +z.");
    if (dom.emitterSetsUpstream)
        logMessage(QString("Plasma starts at the emitter, %1 mm upstream of the first electrode.")
                       .arg(p.firstGridZ_mm, 0, 'f', 3));
    if (dom.emitterLimitsInjection)
        logMessage(QString("Ions injected over the emitter footprint: x %1..%2, y %3..%4 mm.")
                       .arg(p.injectX0, 0, 'f', 3).arg(p.injectX1, 0, 'f', 3)
                       .arg(p.injectY0, 0, 'f', 3).arg(p.injectY1, 0, 'f', 3));
    double z = p.firstGridZ_mm;
    for (size_t k = 0; k < dom.voltages.size(); k++) {
        QStringList ids;
        for (int b : dom.bodies[k]) ids << QString::number(b);
        logMessage(QString("  electrode %1: body %2, z = %3 mm, %4 mm thick, %5 V")
            .arg(k).arg(ids.join("+"))
            .arg(z, 0, 'f', 3)
            .arg(p.grids[k].thickness_mm, 0, 'f', 3)
            .arg(dom.voltages[k], 0, 'f', 0));
        z += p.grids[k].thickness_mm + p.grids[k].gap_mm;
    }
    if (dom.skippedBodies > 0)
        logMessage(QString("%1 solid(s) without a voltage were left out of the domain.")
                       .arg(dom.skippedBodies));
    return true;
}

void MainWindow::onStartStop(bool running) {
    if (running) {
        if (simulator_.getGrid().totalCells == 0) {
            controlPanel_->setRunning(false);
            QMessageBox::warning(this, "No Domain",
                                  "Build the domain first!");
            return;
        }
        currentParams_ = paramsFromPanel();
        // The downstream boundary type is fixed at Build Domain.
        if (currentParams_.neutralizerOn() && !simulator_.getGrid().downstreamNeumann)
            logMessage("WARNING: neutralizer turned on after Build Domain - rebuild the "
                       "domain so the downstream boundary floats, or electrons will be "
                       "swept out of the domain.");
        if (currentParams_.accelFactor <= 1.0)
            logMessage(QString("Note: Accel. Factor = 1, so each step advances erosion and heating "
                               "by only %1 s of real time; the Sputtering and Temperature maps "
                               "will show where it happens but tiny magnitudes. Raise Accel. "
                               "Factor (e.g. 1e9) to watch the grids wear and heat up.")
                           .arg(currentParams_.dt, 0, 'g', 3));
        simThread_->setParams(currentParams_, controlPanel_->stepsPerFrame());
        simThread_->start();
        statusBar()->showMessage("Simulation running...");
        logMessage("Simulation started.");
    } else {
        simThread_->stopAndWait();
        statusBar()->showMessage(
            QString("Simulation paused at step %1.").arg(simulator_.getIteration()));
        logMessage("Simulation paused.");
    }
}

void MainWindow::onSimulationError(const QString& message) {
    stopSimulation();
    statusBar()->showMessage("Simulation stopped: " + message);
    logMessage("ERROR: " + message);
    QMessageBox::critical(this, "Simulation Error", message);
}

void MainWindow::onBatchFinished(double stepsPerSecond) {
    // Runs on the GUI thread. The worker is waiting for frameRendered(),
    // so the simulator is not being stepped while we draw from it.
    {
        QMutexLocker lock(&simThread_->simMutex());
        refreshViews();
        if (simThread_->isRunning()) {
            statusBar()->showMessage(
                QString("Simulation running...  step %1  |  %2 steps/s")
                    .arg(simulator_.getIteration())
                    .arg(stepsPerSecond, 0, 'f', stepsPerSecond < 10 ? 2 : 1));
        }
    }

    // Pick up any parameter edits for the next batch, then release the worker.
    currentParams_ = paramsFromPanel();
    simThread_->setParams(currentParams_, controlPanel_->stepsPerFrame());
    simThread_->frameRendered();
}

void MainWindow::refreshViews() {
    view3D_->updateFromSimulator(simulator_, currentParams_);

    double div = simulator_.getBeamDivergence(currentParams_);
    double saddle = simulator_.getSaddlePointPotential(currentParams_);
    double meanE = simulator_.getMeanIonEnergy();

    controlPanel_->updateDiagnostics(
        simulator_.getIteration(),
        simulator_.getIonCount(),
        simulator_.getElectronCount(),
        div, saddle, meanE,
        simulator_.getGrid().gridTemps);

    // Update contour map views
    sputterView_->updateFromSimulator(simulator_, currentParams_);
    thermalView_->updateFromSimulator(simulator_, currentParams_);

    // Refresh 2D erosion depth map
    auto eMap = simulator_.getErosionMap(currentParams_);
    erosionMap_->setData(eMap.depth_um, eMap.inAccel,
                         eMap.nx, eMap.ny,
                         eMap.Lx_mm, eMap.Ly_mm,
                         eMap.maxDepth_um);

    // Capture GIF frame every render — sim view + erosion map evolve together
    if (gifRecording_) {
        captureGifFrame();
        captureErosionGifFrame();
    }

    // Log diagnostics roughly every 100 iterations (batches may skip the
    // exact multiple, so log when a 100-step boundary was crossed)
    static int lastLogged = -1;
    int it = simulator_.getIteration();
    if (it / 100 != lastLogged / 100 && it >= 100) {
        lastLogged = it;
        logMessage(QString("Step %1: %2 ions, %3 electrons, div=%4 deg, E=%5 eV")
            .arg(it)
            .arg(simulator_.getIonCount())
            .arg(simulator_.getElectronCount())
            .arg(div, 0, 'f', 2)
            .arg(meanE, 0, 'f', 1));
    }
}

void MainWindow::onImportGeometry() {
    GeometryImportDialog dialog(this);
    if (dialog.exec() == QDialog::Accepted && dialog.hasValidMesh()) {
        stopSimulation();
        importedGeometry_ = dialog.getMesh();
        importedWarnings_.clear();
        importedBodyVoltages_ = dialog.getBodyVoltages(&importedWarnings_);
        importedHasEmitter_ = dialog.getEmitterBox(importedEmitLo_, importedEmitHi_);
        importedSection_ = dialog.getSectionBox(importedBox_[0], importedBox_[1],
                                                importedBox_[2], importedBox_[3]);
        statusBar()->showMessage(
            QString("Geometry imported: %1 vertices, %2 triangles. "
                    "Click BUILD DOMAIN to apply.")
                .arg(importedGeometry_.vertices.size())
                .arg(importedGeometry_.triangles.size()));
    }
}

void MainWindow::onMeshSettings() {
    MeshingDialog dialog(meshSettings_, this);

    // Show current stats if we have a grid
    {
        QMutexLocker lock(&simThread_->simMutex());
        if (simulator_.getGrid().totalCells > 0)
            dialog.showStats(meshGen_.getStats(simulator_.getGrid()));
    }

    if (dialog.exec() == QDialog::Accepted) {
        meshSettings_ = dialog.getSettings();
        statusBar()->showMessage("Mesh settings updated. Rebuild domain to apply.");
    }
}

void MainWindow::onReset() {
    stopSimulation();
    simulator_.reset();
    importedGeometry_.clear();
    importedBodyVoltages_.clear();
    importedWarnings_.clear();
    importedHasEmitter_ = false;
    cadDomainActive_ = false;
    view3D_->markGeometryDirty();
    view3D_->updateFromSimulator(simulator_, currentParams_);
    controlPanel_->updateDiagnostics(0, 0, 0, 0, 0, 0, {});
    statusBar()->showMessage("Simulation reset.");
    logMessage("Simulation reset. All particles and fields cleared.");
}

void MainWindow::onExportData() {
    QString path = QFileDialog::getSaveFileName(
        this, "Export Particle Data", "particles.csv",
        "CSV Files (*.csv);;All Files (*)");

    if (path.isEmpty()) return;

    std::ofstream file(path.toStdString());
    if (!file.is_open()) {
        QMessageBox::warning(this, "Export Error", "Could not open file for writing.");
        return;
    }

    // Snapshot under the simulation lock so a running sim can't change the
    // particle arrays mid-write (waits at most one step).
    QMutexLocker lock(&simThread_->simMutex());

    file << "type,x_mm,y_mm,z_mm,vx_m/s,vy_m/s,vz_m/s,energy_eV\n";

    const auto& ions = simulator_.getIons();
    for (size_t i = 0; i < ions.count; i++) {
        if (!ions.alive[i]) continue;
        double v2 = ions.vx[i]*ions.vx[i] + ions.vy[i]*ions.vy[i] + ions.vz[i]*ions.vz[i];
        double E = 0.5 * M_XE * v2 / Q_E;
        const char* type = (ions.species[i] == Species::CEX_Ion) ? "CEX" : "ION";
        file << type << ","
             << ions.x[i] << "," << ions.y[i] << "," << ions.z[i] << ","
             << ions.vx[i] << "," << ions.vy[i] << "," << ions.vz[i] << ","
             << E << "\n";
    }

    const auto& elecs = simulator_.getElectrons();
    for (size_t i = 0; i < elecs.count; i++) {
        if (!elecs.alive[i]) continue;
        double m_e = M_ELECTRON;
        double v2 = elecs.vx[i]*elecs.vx[i] + elecs.vy[i]*elecs.vy[i] + elecs.vz[i]*elecs.vz[i];
        double E = 0.5 * m_e * v2 / Q_E;
        file << "ELEC,"
             << elecs.x[i] << "," << elecs.y[i] << "," << elecs.z[i] << ","
             << elecs.vx[i] << "," << elecs.vy[i] << "," << elecs.vz[i] << ","
             << E << "\n";
    }

    file.close();
    statusBar()->showMessage("Data exported to " + path);
}

void MainWindow::onToggleGifRecording() {
    gifRecording_ = !gifRecording_;

    if (gifRecording_) {
        // Start recording: initialize both GIF writers (main 3D view + erosion
        // map widget). 10 centiseconds = 100 ms between frames.
        gifWriter_.init(view3D_->width(), view3D_->height(), 10);
        erosionGifWriter_.init(erosionMap_->width(), erosionMap_->height(), 10);
        gifRecordAction_->setText("Stop Recording GIF");
        statusBar()->showMessage("GIF recording started (sim view + erosion map)...");
        logMessage("GIF recording started (sim view + erosion map).");
    } else {
        gifRecordAction_->setText("Record GIF");
        statusBar()->showMessage(
            QString("GIF recording stopped. %1 frames captured. Use Save GIF to export.")
                .arg(gifWriter_.frameCount()));
    }
}

void MainWindow::onSaveGif() {
    if (gifWriter_.frameCount() == 0) {
        QMessageBox::information(this, "No Frames",
            "No GIF frames recorded. Start recording (Ctrl+G) during simulation first.");
        return;
    }

    // Stop recording if still active
    if (gifRecording_) {
        gifRecording_ = false;
        gifRecordAction_->setChecked(false);
        gifRecordAction_->setText("Record GIF");
    }

    QString path = QFileDialog::getSaveFileName(
        this, "Save Animated GIF", "simulation.gif",
        "GIF Files (*.gif);;All Files (*)");

    if (path.isEmpty()) return;

    int numFrames = gifWriter_.frameCount();
    statusBar()->showMessage("Saving GIF...");
    logMessage(QString("Saving GIFs with %1 frames...").arg(numFrames));
    QApplication::processEvents();

    bool ok = gifWriter_.finish(path.toStdString());

    // Derive a companion filename for the erosion-map GIF: foo.gif -> foo_erosion.gif
    bool erosionOk = false;
    QString erosionPath;
    int erosionFrames = erosionGifWriter_.frameCount();
    if (erosionFrames > 0) {
        int dot = path.lastIndexOf('.');
        if (dot < 0) {
            erosionPath = path + "_erosion.gif";
        } else {
            erosionPath = path.left(dot) + "_erosion" + path.mid(dot);
        }
        erosionOk = erosionGifWriter_.finish(erosionPath.toStdString());
    }

    if (ok) {
        QString msg = QString("GIF saved: %1 (%2 frames)").arg(path).arg(numFrames);
        if (erosionOk) {
            msg += QString("; erosion map: %1 (%2 frames)")
                     .arg(erosionPath).arg(erosionFrames);
        }
        statusBar()->showMessage(msg);
        logMessage(msg);
    } else {
        QMessageBox::warning(this, "Save Error", "Failed to write GIF file.");
        statusBar()->showMessage("GIF save failed.");
        logMessage("GIF save failed.");
    }
}

void MainWindow::captureGifFrame() {
#ifdef USE_VTK
    auto renderWindow = view3D_->renderWindow();
    if (!renderWindow) return;

    renderWindow->Render();

    auto windowToImage = vtkSmartPointer<vtkWindowToImageFilter>::New();
    windowToImage->SetInput(renderWindow);
    windowToImage->SetInputBufferTypeToRGB();
    windowToImage->ReadFrontBufferOff();
    windowToImage->Update();

    auto* imageData = windowToImage->GetOutput();
    if (!imageData) return;

    int* dims = imageData->GetDimensions();
    int w = dims[0];
    int h = dims[1];
    if (w <= 0 || h <= 0) return;

    // Reinitialize GIF writer if capture size differs from init size
    // (happens due to DPI scaling: VTK render size != Qt widget size)
    if (gifWriter_.frameCount() == 0) {
        gifWriter_.init(w, h, 10);
    }

    auto* pixels = static_cast<uint8_t*>(
        imageData->GetScalarPointer());
    if (!pixels) return;

    // VTK gives bottom-up rows; flip vertically for GIF (top-down)
    std::vector<uint8_t> flipped(w * h * 3);
    for (int y = 0; y < h; y++) {
        memcpy(&flipped[y * w * 3],
               &pixels[(h - 1 - y) * w * 3],
               w * 3);
    }

    gifWriter_.addFrameRGB(flipped.data());
#else
    // Fallback: capture from QWidget
    QPixmap pixmap = view3D_->grab();
    QImage img = pixmap.toImage().convertToFormat(QImage::Format_RGBA8888);

    if (gifWriter_.frameCount() == 0) {
        gifWriter_.init(img.width(), img.height(), 10);
    }

    gifWriter_.addFrame(img.constBits());
#endif
}

void MainWindow::captureErosionGifFrame() {
    if (!erosionMap_) return;

    // The erosion widget is a plain QWidget, not VTK — grab it as a pixmap
    // and convert to the RGBA buffer GifWriter expects.
    QPixmap pixmap = erosionMap_->grab();
    if (pixmap.isNull()) return;
    QImage img = pixmap.toImage().convertToFormat(QImage::Format_RGBA8888);

    // (Re)init on first frame — the widget may have been resized since
    // onToggleGifRecording, same DPI-mismatch guard as the main view.
    if (erosionGifWriter_.frameCount() == 0) {
        erosionGifWriter_.init(img.width(), img.height(), 10);
    }

    erosionGifWriter_.addFrame(img.constBits());
}

void MainWindow::runDemoAndScreenshot(const QString& path, int steps) {
    onBuildDomain();
    currentParams_ = paramsFromPanel();
    for (int i = 0; i < steps; i++) simulator_.step(currentParams_);
    for (auto* v : {view3D_, sputterView_, thermalView_})
        v->updateFromSimulator(simulator_, currentParams_);
    controlPanel_->updateDiagnostics(simulator_.getIteration(), simulator_.getIonCount(),
                                     simulator_.getElectronCount(),
                                     simulator_.getBeamDivergence(currentParams_),
                                     simulator_.getSaddlePointPotential(currentParams_),
                                     simulator_.getMeanIonEnergy(),
                                     simulator_.getGrid().gridTemps);
    // Let the camera animation finish, then grab the whole window
    QTimer::singleShot(1200, this, [this, path]() {
#ifdef USE_VTK
        // QOpenGLWidget content: grab the framebuffer and paint it over the
        // window grab so the 3D view is included.
        QPixmap win = grab();
        QPainter p(&win);
        for (auto* v : {static_cast<QOpenGLWidget*>(view3D_), static_cast<QOpenGLWidget*>(sputterView_)}) {
            if (!v->isVisible()) continue;
            QImage fb = v->grabFramebuffer();
            QPoint at = v->mapTo(this, QPoint(0, 0));
            p.drawImage(QRect(at, v->size()), fb);
        }
        p.end();
        win.save(path);
#else
        grab().save(path);
#endif
        QApplication::quit();
    });
}

} // namespace BEMCS

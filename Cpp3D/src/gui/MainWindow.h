#pragma once
#include "core/Simulator3D.h"
#include "geometry/MeshGenerator.h"
#include "geometry/Mesh3D.h"
#include "gui/SimulationView3D.h"
#include "gui/ControlPanel.h"
#include "gui/ErosionMapWidget.h"

#include "gui/GifWriter.h"
#include "gui/SimulationThread.h"

#include <QMainWindow>
#include <QTimer>
#include <QTextEdit>
#include <QDockWidget>
#include <QMap>
#include <QStringList>
#include <map>
#include <memory>

namespace BEMCS {

// ============================================================================
// Main Application Window
//
// Combines the 3D visualization, control panel, and connects all
// GUI signals to the simulator.
// ============================================================================
class MainWindow : public QMainWindow {
    Q_OBJECT
    friend class HeatmapHarness;   // tests/gui_heatmap_harness.cpp (BUILD_GUI_HARNESS)

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

    // Build the default domain, run `steps` steps and save a screenshot of
    // the window (used for documentation: PYBEMCS3D --screenshot file.png).
    void runDemoAndScreenshot(const QString& path, int steps);

private slots:
    void onBuildDomain();
    void onStartStop(bool running);
    void onImportGeometry();
    void onMeshSettings();
    void onReset();
    void onExportData();
    void onToggleGifRecording();
    void onSaveGif();
    void onBatchFinished(double stepsPerSecond);
    void onSimulationError(const QString& message);

private:
    void setupMenuBar();
    void createStatusBar();
    void setupLogWindow();
    void setupContourDocks();
    void captureGifFrame();
    void captureErosionGifFrame();
    void logMessage(const QString& msg);
    void stopSimulation();          // stop the worker and reset the button
    void refreshViews();            // draw everything from the simulator
    // Panel parameters, with the geometry replaced by the CAD domain's
    // when the domain was built from an imported STEP file.
    SimParams paramsFromPanel() const;
    bool buildDomainFromImport();

    // Core simulation
    Simulator3D simulator_;
    SimParams currentParams_;
    MeshGenerator meshGen_;
    MeshGenerator::MeshSettings meshSettings_;

    // Imported geometry and its electrode assignments from the dialog
    SurfaceMesh importedGeometry_;
    std::map<int, double> importedBodyVoltages_;   // CAD bodyId -> V
    QStringList importedWarnings_;
    bool importedHasEmitter_ = false;
    Vec3 importedEmitLo_, importedEmitHi_;
    bool importedSection_ = false;             // section box below is valid
    double importedBox_[4] = {0, 0, 0, 0};
    bool cadDomainActive_ = false;             // current domain came from CAD
    SimParams cadGeometry_;                    // its geometry fields

    // GUI components
    SimulationView3D* view3D_;
    ControlPanel* controlPanel_;
    SimulationThread* simThread_;

    // GIF recording
    GifWriter gifWriter_;          // main 3D view
    GifWriter erosionGifWriter_;   // erosion-map widget, saved alongside
    bool gifRecording_ = false;
    QAction* gifRecordAction_ = nullptr;

    // Log window
    QTextEdit* logWindow_;
    QDockWidget* logDock_;

    // Contour map docks
    SimulationView3D* sputterView_;
    SimulationView3D* thermalView_;
    QDockWidget* sputterDock_;
    QDockWidget* thermalDock_;

    // Erosion map dock (2D groove-depth heat-map)
    ErosionMapWidget* erosionMap_;
    QDockWidget* erosionDock_;
};

} // namespace BEMCS

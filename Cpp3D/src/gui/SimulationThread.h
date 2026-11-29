#pragma once
#include "core/Simulator3D.h"

#include <QThread>
#include <QMutex>
#include <QSemaphore>
#include <QString>
#include <atomic>

namespace BEMCS {

// ============================================================================
// Background simulation thread
//
// Runs batches of Simulator3D::step() off the GUI thread so the window stays
// responsive while the physics runs. Handshake with the GUI:
//
//   worker: run a batch of steps -> emit batchFinished() -> wait for
//           frameRendered() -> next batch
//   GUI:    on batchFinished, draw from the simulator, then frameRendered()
//
// The simulator is therefore never stepped while the GUI draws from it.
// Every step also holds simMutex(), so other GUI code that reads the
// simulator while a run is going (export, mesh stats) locks that mutex and
// waits at most one step.
// ============================================================================
class SimulationThread : public QThread {
    Q_OBJECT

public:
    SimulationThread(Simulator3D& sim, QObject* parent = nullptr);
    ~SimulationThread() override;

    // Parameters used by the next batch (thread-safe; call from the GUI).
    void setParams(const SimParams& params, int stepsPerBatch);

    // Ask the loop to end after the current step and wait for it to exit.
    void stopAndWait();

    // GUI calls this after it has drawn the batch it was given.
    void frameRendered();

    QMutex& simMutex() { return simMutex_; }

signals:
    // A batch is done. stepsPerSecond is measured over that batch only
    // (physics time, excluding the wait for the GUI).
    void batchFinished(double stepsPerSecond);
    void simulationError(const QString& message);

protected:
    void run() override;

private:
    Simulator3D& sim_;
    QMutex simMutex_;              // held during each step

    QMutex paramMutex_;            // guards params_ / stepsPerBatch_
    SimParams params_;
    int stepsPerBatch_ = 1;

    QSemaphore frameAck_;          // released by frameRendered()
    std::atomic<bool> stopRequested_{false};
};

} // namespace BEMCS

#include "gui/SimulationThread.h"

#include <QElapsedTimer>
#include <QMutexLocker>
#include <exception>

namespace BEMCS {

SimulationThread::SimulationThread(Simulator3D& sim, QObject* parent)
    : QThread(parent), sim_(sim) {}

SimulationThread::~SimulationThread() {
    stopAndWait();
}

void SimulationThread::setParams(const SimParams& params, int stepsPerBatch) {
    QMutexLocker lock(&paramMutex_);
    params_ = params;
    stepsPerBatch_ = stepsPerBatch < 1 ? 1 : stepsPerBatch;
}

void SimulationThread::stopAndWait() {
    if (!isRunning()) return;
    stopRequested_ = true;
    frameAck_.release();           // wake the loop if it is waiting on the GUI
    wait();
}

void SimulationThread::frameRendered() {
    frameAck_.release();
}

void SimulationThread::run() {
    stopRequested_ = false;
    frameAck_.acquire(frameAck_.available());   // drop stale acks
    sim_.isRunning = true;

    try {
        while (!stopRequested_) {
            SimParams p;
            int n;
            {
                QMutexLocker lock(&paramMutex_);
                p = params_;
                n = stepsPerBatch_;
            }

            QElapsedTimer timer;
            timer.start();
            int done = 0;
            for (; done < n && !stopRequested_; done++) {
                QMutexLocker lock(&simMutex_);
                sim_.step(p);
            }
            if (done == 0) break;

            const double secs = timer.nsecsElapsed() * 1e-9;
            emit batchFinished(secs > 0.0 ? done / secs : 0.0);

            // Wait until the GUI has drawn this batch (or a stop request).
            frameAck_.acquire();
        }
    } catch (const std::exception& e) {
        emit simulationError(QString::fromStdString(e.what()));
    } catch (...) {
        emit simulationError("Unknown error in simulation step");
    }

    sim_.isRunning = false;
}

} // namespace BEMCS

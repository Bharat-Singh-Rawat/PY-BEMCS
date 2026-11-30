#pragma once
#include "Grid3D.h"
#include "Particle.h"
#include "PoissonSolver3D.h"
#include "BorisPusher3D.h"
#include "ParticleManager.h"
#include "CollisionHandler.h"
#include "SputteringModel.h"
#include "ThermalSolver3D.h"
#include <atomic>
#include <string>

namespace BEMCS {

// ============================================================================
// 3D PIC Simulator Orchestrator
//
// Manages the full simulation loop: inject → accumulate → solve fields →
// push → collisions → sputtering → thermal → cleanup
// ============================================================================
class Simulator3D {
public:
    // Where the particle neutralizer injects electrons, after resolving the
    // "auto" (<= 0) settings and clamping explicit ones so that every
    // electron starts inside the domain and downstream of the grids.
    // `warning` is non-empty when a user value had to be clamped.
    struct NeutralizerPlacement {
        double z_mm = 0.0;
        double r_mm = 0.0;
        std::string warning;
    };
    static NeutralizerPlacement resolveNeutralizer(const SimParams& params,
                                                   const Grid3D& grid);

    Simulator3D();

    // Build the simulation domain from parameters
    void buildDomain(const SimParams& params);

    // Build the domain from voxelised electrodes (e.g. imported CAD bodies).
    // masks[k] (size nx*ny*nz for the grid described by params) marks the
    // nodes of electrode k, held at voltages[k]. params.grids should still
    // describe the electrodes' z extents (thickness/gap) and voltages, since
    // the plasma potential, CEX region and diagnostics use them.
    void buildDomainFromMasks(const SimParams& params,
                              const std::vector<std::vector<uint8_t>>& masks,
                              const std::vector<double>& voltages);

    // Execute one simulation timestep. Returns true if mesh was modified.
    bool step(const SimParams& params);

    // Reset everything
    void reset();

    // Accessors
    const Grid3D& getGrid() const { return grid_; }
    Grid3D& getGrid() { return grid_; }
    const ParticleArray& getIons() const { return ions_; }
    // Mutable access, e.g. to add an external ion source between steps
    ParticleArray& getIonsMutable() { return ions_; }
    const ParticleArray& getElectrons() const { return electrons_; }
    int getIteration() const { return iteration_; }
    double getTime() const { return iteration_ * dt_; }

    // Exit face [mm] of the last grid (0 without grids).
    static double lastGridExitZ(const SimParams& params);
    // Net ion weight that crossed the last grid's exit plane last step.
    double getBeamExitWeight() const { return ionExitWeight_; }

    // Diagnostics
    double getBeamDivergence(const SimParams& params) const;
    double getSaddlePointPotential(const SimParams& params) const;
    double getMeanIonEnergy() const;
    int getIonCount() const { return static_cast<int>(ions_.count); }
    int getElectronCount() const { return static_cast<int>(electrons_.count); }
    const PoissonSolver3D::Stats& getFieldSolveStats() const { return poisson_.lastStats(); }

    // Ion current [A] that struck each electrode (grid mask) during the
    // last step: impingement diagnostic.
    const std::vector<double>& getElectrodeIonCurrent() const { return electrodeCurrent_; }
    // Ion impacts on electrodes during the last step (for diagnostics)
    const ParticleManager::HitInfo& getLastIonHits() const { return lastIonHits_; }

    // Erosion map diagnostics: 2D heat-map of cumulative groove depth at the
    // downstream face of the acceleration grid. depth_um is indexed as
    // iy*nx + ix (so sized ny*nx). inAccel marks which columns intersected
    // the original accel-grid mask at all, so the renderer can distinguish
    // "accel region with zero erosion" from "outside accel region".
    struct ErosionMap {
        int nx = 0, ny = 0;
        double Lx_mm = 0.0, Ly_mm = 0.0;
        std::vector<double>  depth_um;
        std::vector<uint8_t> inAccel;
        double maxDepth_um = 0.0;
    };

    // Returns the index of the grid with the most negative voltage
    // (conventionally the accel grid). Returns -1 if no grids are defined.
    int getAccelGridIndex(const SimParams& params) const;

    // Build the 2D erosion-depth map over the full (nx × ny) transverse plane.
    ErosionMap getErosionMap(const SimParams& params) const;

    // Thread-safe running flag
    std::atomic<bool> isRunning{false};

private:
    Grid3D grid_;
    ParticleArray ions_;
    ParticleArray electrons_;

    PoissonSolver3D poisson_;
    BorisPusher3D pusher_;
    ParticleManager particleMgr_;
    CollisionHandler collisions_;
    SputteringModel sputtering_;
    ThermalSolver3D thermal_;

    int iteration_ = 0;
    double dt_ = 1e-9;
    double macroWeight_ = 1.0;  // computed at buildDomain, reused every step
    ParticleManager::HitInfo lastIonHits_;
    std::vector<double> electrodeCurrent_;

    // Common setup after the grid geometry exists: plasma plane, macro
    // weight, RNG seeds and the initial field solve.
    void finishBuild(const SimParams& params);

    // Update grid_.plume* from params and the current ion population.
    void updatePlumeModel(const SimParams& p);

    // Net ion weight that crossed the last grid's exit plane (downstream
    // minus upstream) during the last step: the extracted beam current
    // times dt, emitted by the current-balanced neutralizer.
    double ionExitWeight_ = 0.0;
    double neutCarry_ = 0.0;      // fractional neutralizer macro-electrons
};

} // namespace BEMCS

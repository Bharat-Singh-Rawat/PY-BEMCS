#include "core/Simulator3D.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>
#include <numeric>

namespace BEMCS {

Simulator3D::Simulator3D() {
    ions_.reserve(100000);
    electrons_.reserve(100000);
}

void Simulator3D::buildDomain(const SimParams& params) {
    dt_ = params.dt;
    iteration_ = 0;

    // Compute macro weight to ensure ~50 macro-ions injected per timestep
    double rAperture = params.grids.empty() ? 1.0 : params.grids[0].hole_radius_mm;
    double apertureArea = PI * (rAperture * 1e-3) * (rAperture * 1e-3);
    double v_bohm = std::sqrt(Q_E * params.electronTemp_eV / M_XE);
    double I_ion = Q_E * 0.61 * params.plasmaDensity * v_bohm * apertureArea;
    double targetIonsPerStep = 500.0;
    double autoWeight = (I_ion * params.dt) / (Q_E * targetIonsPerStep);

    SimParams p = params;
    p.macroWeight = std::max(autoWeight, 1.0);
    macroWeight_ = p.macroWeight;  // persist so every step uses the right weight

    grid_.buildDomain(p);
    ions_.clear();
    electrons_.clear();
    particleMgr_.seed(params.rngSeed);
    collisions_.seed(params.rngSeed ? params.rngSeed + 1u : 0u);

    // Initial Poisson-Boltzmann solve from V = 0: allow plenty of Newton
    // steps and CG iterations; later steps are warm-started.
    poisson_.solveWithBoltzmann(grid_, p, 30, 5000);
}

bool Simulator3D::step(const SimParams& params) {
    iteration_++;
    bool remeshed = false;

    // Use the macroWeight computed at buildDomain time.
    // getParams() returns the struct default (3e5) which gives ~0 injections/step.
    SimParams p = params;
    p.macroWeight = macroWeight_;

    // ── RF co-extraction: modulate grid voltage ────────────────────────
    if (p.rfEnable && !p.grids.empty()) {
        int rfIdx = p.rfGridIndex;
        if (rfIdx < static_cast<int>(grid_.gridMasks.size())) {
            double t = iteration_ * dt_;
            double f_hz = p.rfFreqMHz * 1e6;
            double v_rf = p.rfAmplitudeV * std::sin(2.0 * PI * f_hz * t);

            for (size_t i = 0; i < grid_.totalCells; i++) {
                if (grid_.gridMasks[rfIdx][i]) {
                    grid_.V_fixed[i] = p.grids[rfIdx].voltage_V + v_rf;
                }
            }
            poisson_.solveWithBoltzmann(grid_, p, 3, 1000);
        }
    }

    // ── A. Inject particles ────────────────────────────────────────────
    particleMgr_.injectIons(ions_, grid_, p);
    particleMgr_.injectSourceElectrons(electrons_, grid_, p);
    particleMgr_.injectNeutralizerElectrons(electrons_, grid_, p);

    // ── B. Accumulate charge density ───────────────────────────────────
    grid_.clearRho();
    particleMgr_.accumulateCharge(ions_, grid_, +1.0, p.macroWeight);
    particleMgr_.accumulateCharge(electrons_, grid_, -1.0, p.macroWeight);
    grid_.finalizeChargeDensity();

    // ── C. Poisson solve (Newton, warm-started from the last step) ──────
    poisson_.solveWithBoltzmann(grid_, p, 5, 1000);

    // ── D. Boris push ──────────────────────────────────────────────────
    if (ions_.count > 0) {
        pusher_.push(ions_, grid_, dt_, Q_E / M_XE);
    }
    if (electrons_.count > 0) {
        pusher_.push(electrons_, grid_, dt_, -Q_E / M_ELECTRON);
    }

    // ── E. Hit detection & removal ─────────────────────────────────────
    auto ionHits = particleMgr_.removeDeadParticles(ions_, grid_, M_XE, dt_, true);
    particleMgr_.removeDeadParticles(electrons_, grid_, M_ELECTRON, dt_, false);

    // ── F. Thermal effects ─────────────────────────────────────────────
    if (p.simMode == SimParams::Both || p.simMode == SimParams::Thermal) {
        thermal_.advance(grid_, ionHits, M_XE, p);
        thermal_.updateGridTemps(grid_);
    }

    // ── G. Secondary electron emission ─────────────────────────────────
    collisions_.processSecondaryEmission(electrons_, ionHits, grid_, p);

    // ── H. Sputtering / erosion ────────────────────────────────────────
    if (p.simMode == SimParams::Both || p.simMode == SimParams::Erosion) {
        if (sputtering_.accumulateDamage(grid_, ionHits, p)) {
            // Cells eroded — rebuild interior mask and re-solve potential
            // (sputtering already cleared isBound/gridMasks for removed cells)
            grid_.rebuildInteriorMask();
            poisson_.solveWithBoltzmann(grid_, p, 10, 2000);
            remeshed = true;
        }
    }

    // ── I. CEX collisions ──────────────────────────────────────────────
    collisions_.processCEX(ions_, grid_, p);

    return remeshed;
}

void Simulator3D::reset() {
    iteration_ = 0;
    ions_.clear();
    electrons_.clear();
    grid_ = Grid3D();
}

double Simulator3D::getBeamDivergence(const SimParams& params) const {
    if (ions_.count < 5) return std::nan("");

    // Post-grid region (beam along Z)
    double maxGridZ = params.firstGridZ_mm;
    for (const auto& g : params.grids) {
        maxGridZ += g.thickness_mm + g.gap_mm;
    }

    std::vector<double> angles;
    for (size_t i = 0; i < ions_.count; i++) {
        if (!ions_.alive[i]) continue;
        if (ions_.species[i] == Species::CEX_Ion) continue;
        if (ions_.z[i] <= maxGridZ) continue;

        double vPerp = std::sqrt(ions_.vx[i] * ions_.vx[i] +
                                 ions_.vy[i] * ions_.vy[i]);
        double angle = std::abs(std::atan2(vPerp, ions_.vz[i])) * 180.0 / PI;
        angles.push_back(angle);
    }

    if (angles.size() < 5) return std::nan("");

    std::sort(angles.begin(), angles.end());
    size_t idx95 = static_cast<size_t>(0.95 * angles.size());
    return angles[std::min(idx95, angles.size() - 1)];
}

double Simulator3D::getSaddlePointPotential(const SimParams& params) const {
    if (params.grids.size() < 2) return 0.0;

    double g2Start = params.firstGridZ_mm + params.grids[0].thickness_mm + params.grids[0].gap_mm;
    double g2Center = g2Start + params.grids[1].thickness_mm / 2.0;

    int ix = grid_.nx / 2;
    int iy = grid_.ny / 2;
    int iz = std::clamp(static_cast<int>(g2Center / grid_.dz), 0, grid_.nz - 1);

    return grid_.V[grid_.idx(ix, iy, iz)];
}

double Simulator3D::getMeanIonEnergy() const {
    if (ions_.count == 0) return 0.0;

    double sumE = 0.0;
    int count = 0;
    for (size_t i = 0; i < ions_.count; i++) {
        if (!ions_.alive[i]) continue;
        double v2 = ions_.vx[i] * ions_.vx[i] +
                    ions_.vy[i] * ions_.vy[i] +
                    ions_.vz[i] * ions_.vz[i];
        sumE += 0.5 * M_XE * v2 / Q_E;
        count++;
    }
    return count > 0 ? sumE / count : 0.0;
}

int Simulator3D::getAccelGridIndex(const SimParams& params) const {
    if (params.grids.empty()) return -1;
    int best = 0;
    double vBest = params.grids[0].voltage_V;
    for (size_t gi = 1; gi < params.grids.size(); gi++) {
        if (params.grids[gi].voltage_V < vBest) {
            vBest = params.grids[gi].voltage_V;
            best = static_cast<int>(gi);
        }
    }
    return best;
}

Simulator3D::ErosionMap
Simulator3D::getErosionMap(const SimParams& params) const {
    ErosionMap m;

    int gi = getAccelGridIndex(params);
    if (gi < 0 || gi >= static_cast<int>(grid_.originalGridMasks.size())) return m;
    const auto& origMask = grid_.originalGridMasks[gi];
    if (origMask.empty()) return m;

    m.nx = grid_.nx;
    m.ny = grid_.ny;
    m.Lx_mm = grid_.Lx;
    m.Ly_mm = grid_.Ly;
    m.depth_um.assign(static_cast<size_t>(m.nx) * m.ny, 0.0);
    m.inAccel.assign(static_cast<size_t>(m.nx) * m.ny, 0);

    const int nz = grid_.nz;
    const double dz = grid_.dz;

    // For every transverse column, walk down from the top of the domain
    // until we find the downstream-most original accel-grid voxel, then
    // keep walking inward while cells are eroded. The consecutive eroded-
    // cell count × dz is the groove depth at that (x, y).
    #pragma omp parallel for collapse(2)
    for (int iy = 0; iy < m.ny; iy++) {
        for (int ix = 0; ix < m.nx; ix++) {
            int iz_down = -1;
            for (int iz = nz - 1; iz >= 0; iz--) {
                if (origMask[grid_.idx(ix, iy, iz)]) { iz_down = iz; break; }
            }
            if (iz_down < 0) continue;  // no accel material in this column

            size_t flat = static_cast<size_t>(iy) * m.nx + ix;
            m.inAccel[flat] = 1;

            int eroded = 0;
            for (int iz = iz_down; iz >= 0; iz--) {
                size_t id = grid_.idx(ix, iy, iz);
                if (!origMask[id]) break;        // exited accel material
                if (grid_.isBound[id]) break;    // hit surviving material
                eroded++;
            }
            m.depth_um[flat] = eroded * dz * 1000.0;  // mm → μm
        }
    }

    // maxDepth (serial reduce is fine — map size is ny*nx, no hot path).
    for (double v : m.depth_um) {
        if (v > m.maxDepth_um) m.maxDepth_um = v;
    }

    return m;
}

} // namespace BEMCS

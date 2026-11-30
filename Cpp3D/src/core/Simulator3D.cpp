#include "core/Simulator3D.h"
#include "core/Constants.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <functional>
#include <numeric>

namespace BEMCS {

Simulator3D::Simulator3D() {
    ions_.reserve(100000);
    electrons_.reserve(100000);
}

void Simulator3D::buildDomain(const SimParams& params) {
    grid_.buildDomain(params);
    finishBuild(params);
}

void Simulator3D::buildDomainFromMasks(const SimParams& params,
                                       const std::vector<std::vector<uint8_t>>& masks,
                                       const std::vector<double>& voltages) {
    grid_.initialize(params);
    for (size_t k = 0; k < masks.size(); k++) {
        std::vector<uint8_t> m(grid_.totalCells, 0);
        const size_t n = std::min(masks[k].size(), grid_.totalCells);
        for (size_t i = 0; i < n; i++) {
            if (!masks[k][i]) continue;
            m[i] = 1;
            grid_.isBound[i] = 1;
            grid_.V_fixed[i] = voltages[k];
        }
        grid_.gridMasks.push_back(std::move(m));
        grid_.gridTemps.push_back(300.0);
    }
    grid_.originalGridMasks = grid_.gridMasks;

    // Upstream plasma face and downstream plane, as in Grid3D::buildDomain
    const double vPlasma = params.grids.empty() ? 1000.0 + params.plasmaOffset_V
                         : params.grids[0].voltage_V + params.plasmaOffset_V;
    for (int iy = 0; iy < grid_.ny; iy++)
        for (int ix = 0; ix < grid_.nx; ix++) {
            size_t id = grid_.idx(ix, iy, 0);
            grid_.isBound[id] = 1;
            grid_.V_fixed[id] = vPlasma;
            size_t top = grid_.idx(ix, iy, grid_.nz - 1);
            if (!grid_.downstreamNeumann && !grid_.isBound[top]) grid_.V_fixed[top] = grid_.downstreamV;
        }
    grid_.rebuildInteriorMask();
    finishBuild(params);
}

void Simulator3D::finishBuild(const SimParams& params) {
    dt_ = params.dt;
    iteration_ = 0;
    ionExitWeight_ = 0.0;
    neutCarry_ = 0.0;

    // Macro weight: ~500 macro-ions injected per step from the Bohm flux
    // over the injection area.
    double area;
    if (params.injectFullCrossSection) {
        area = (grid_.Lx * 1e-3) * (grid_.Ly * 1e-3);
    } else {
        double r = params.grids.empty() ? 1.0 : params.grids[0].hole_radius_mm;
        area = PI * (r * 1e-3) * (r * 1e-3);
    }
    if (params.injectBox)
        area = ((params.injectX1 - params.injectX0) * 1e-3) *
               ((params.injectY1 - params.injectY0) * 1e-3);
    double v_bohm = std::sqrt(Q_E * params.electronTemp_eV / M_XE);
    double I_ion = Q_E * 0.61 * params.plasmaDensity * v_bohm * area;
    double targetIonsPerStep = 500.0;
    double autoWeight = (I_ion * params.dt) / (Q_E * targetIonsPerStep);

    SimParams p = params;
    p.macroWeight = std::max(autoWeight, 1.0);
    macroWeight_ = p.macroWeight;  // persist so every step uses the right weight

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
    if (p.neutralizerOn()) {
        const auto np = resolveNeutralizer(p, grid_);
        SimParams pn = p;
        pn.neutX_mm = np.z_mm;
        pn.neutR_mm = np.r_mm;
        if (p.neutCurrentBalance) {
            // Emit the beam current extracted last step (carry the fraction;
            // a net backflow of ions is netted against later emission).
            neutCarry_ += ionExitWeight_ / p.macroWeight;
            // Space-charge limit: a neutralizer cannot drive electrons into a
            // plume that already holds more electron than ion charge (the
            // plume potential falls to the cathode's and emission stops).
            // Without it the heavy macro-electrons, which leave the domain
            // far more slowly than the beam ions, over-neutralise the plume
            // (up to ~120% in the physics test) and the negative space
            // charge pushes them out of the beam. Current not emitted is dropped, not stored.
            const double zE = params.grids.empty() ? 0.0 : lastGridExitZ(params);
            double qi = 0.0, qe = 0.0;
            #pragma omp parallel for reduction(+:qi) schedule(static)
            for (int i = 0; i < static_cast<int>(ions_.count); i++)
                if (ions_.alive[i] && ions_.z[i] >= zE) qi += ions_.weight[i];
            #pragma omp parallel for reduction(+:qe) schedule(static)
            for (int i = 0; i < static_cast<int>(electrons_.count); i++)
                if (electrons_.alive[i] && electrons_.z[i] >= zE) qe += electrons_.weight[i];
            neutCarry_ = std::min(neutCarry_, std::max(0.0, (qi - qe) / p.macroWeight));
            pn.neutRate = neutCarry_ > 0.0 ? static_cast<int>(neutCarry_) : 0;
            neutCarry_ -= pn.neutRate;
        }
        // Where the electrons start (see SimParams::neutX_mm / neutR_mm).
        // The macro-electrons here are m_Xe/100, ~2400x heavier than real
        // ones: at 2-5 eV they move ~0.01-0.02 mm per ns, slower than the beam
        // ions, where real electrons cross the plume in a few ns. Emitted
        // on one plane they pile up there as a virtual cathode 15-30 V
        // below the beam, fall into it with far more energy than its ~5 V
        // radial well and spread uniformly over the cell. So by default
        // (auto Z) they are emitted along the beam, at the positions of
        // beam ions downstream of the grids: the distribution fast real
        // electrons set up within a few ns. With an explicit Z they start
        // on that plane, at the transverse positions of the ions near it
        // (auto radius) or uniformly over the given disc.
        std::vector<Vec3> sites;
        if (pn.neutRate > 0 && (p.neutX_mm <= 0.0 || p.neutR_mm <= 0.0)) {
            const double zE = lastGridExitZ(p);
            const bool volume = p.neutX_mm <= 0.0;
            const double half = 5.0 * grid_.dz;
            for (size_t i = 0; i < ions_.count; i++) {
                if (!ions_.alive[i] || ions_.species[i] != Species::Ion) continue;
                const double z = ions_.z[i];
                if (volume ? (z > zE + grid_.dz && z < grid_.Lz)
                           : std::abs(z - np.z_mm) <= half)
                    sites.emplace_back(ions_.x[i], ions_.y[i], volume ? z : np.z_mm);
            }
            // Explicit plane the beam front has not reached yet: emit at
            // the beam's transverse positions downstream of the grids.
            if (sites.empty() && !volume)
                for (size_t i = 0; i < ions_.count; i++)
                    if (ions_.alive[i] && ions_.species[i] == Species::Ion && ions_.z[i] > zE)
                        sites.emplace_back(ions_.x[i], ions_.y[i], np.z_mm);
        }
        particleMgr_.injectNeutralizerElectrons(electrons_, grid_, pn, &sites);
    }

    // ── B. Accumulate charge density ───────────────────────────────────
    grid_.clearRho();
    particleMgr_.accumulateCharge(ions_, grid_, +1.0, p.macroWeight);
    particleMgr_.accumulateCharge(electrons_, grid_, -1.0, p.macroWeight);
    grid_.finalizeChargeDensity();

    updatePlumeModel(p);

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
    // Extracted beam current for the current-balanced neutralizer: net ion
    // weight that crossed the last grid's exit plane this step (z before
    // the push is z - vz dt). Measuring it at the grids rather than at
    // z = Lz starts emission as soon as the beam leaves the optics, and the
    // electrons emitted then match the ion charge entering the plume.
    {
        const double zE = params.grids.empty() ? grid_.Lz : lastGridExitZ(params);
        const double dzPerV = dt_ * 1000.0;   // m/s -> mm per step
        double w = 0.0;
        #pragma omp parallel for reduction(+:w) schedule(static)
        for (int i = 0; i < static_cast<int>(ions_.count); i++) {
            if (!ions_.alive[i]) continue;
            const double z1 = ions_.z[i], z0 = z1 - ions_.vz[i] * dzPerV;
            if (z0 < zE && z1 >= zE) w += ions_.weight[i];
            else if (z0 >= zE && z1 < zE) w -= ions_.weight[i];
        }
        ionExitWeight_ = w;
    }
    auto ionHits = particleMgr_.removeDeadParticles(ions_, grid_, M_XE, dt_, true);
    auto electronHits = particleMgr_.removeDeadParticles(electrons_, grid_, M_ELECTRON, dt_, true);

    electrodeCurrent_.assign(grid_.gridMasks.size(), 0.0);
    for (size_t h = 0; h < ionHits.hitIndices.size(); h++) {
        const size_t id = grid_.idx(ionHits.hitIx[h], ionHits.hitIy[h], ionHits.hitIz[h]);
        for (size_t k = 0; k < grid_.originalGridMasks.size(); k++)
            if (grid_.originalGridMasks[k][id]) { electrodeCurrent_[k] += Q_E * ionHits.hitWeight[h] / dt_; break; }
    }

    lastIonHits_ = ionHits;

    // ── F. Thermal effects ─────────────────────────────────────────────
    if (p.simMode == SimParams::Both || p.simMode == SimParams::Thermal) {
        thermal_.advance(grid_, ionHits, M_XE, p);
        thermal_.updateGridTemps(grid_);
    }

    // ── G. Secondary electron emission ─────────────────────────────────
    collisions_.processSecondaryEmission(electrons_, ionHits, electronHits, grid_, p);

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

double Simulator3D::lastGridExitZ(const SimParams& params) {
    if (params.grids.empty()) return 0.0;
    double z = params.firstGridZ_mm;
    for (size_t i = 0; i < params.grids.size(); i++) {
        z += params.grids[i].thickness_mm;
        if (i + 1 < params.grids.size()) z += params.grids[i].gap_mm;
    }
    return z;
}

Simulator3D::NeutralizerPlacement
Simulator3D::resolveNeutralizer(const SimParams& params, const Grid3D& grid) {
    NeutralizerPlacement out;
    // Report lengths in the units the user typed (undo dimensional scaling).
    const double s = params.dimScaleFactor > 0.0 ? params.dimScaleFactor : 1.0;
    auto mm = [s](double v) {
        char b[32]; std::snprintf(b, sizeof b, "%.3g", v * s); return std::string(b);
    };

    const double zExit = lastGridExitZ(params);

    // Allowed plane: one cell past the grids to one cell inside z = Lz.
    const double zMax = grid.Lz - grid.dz;
    const double zMin = std::min(zExit + grid.dz, zMax);
    if (zExit + grid.dz > zMax)
        out.warning += "Lz leaves no room downstream of the grids for the "
                       "neutralizer (last grid exit at " + mm(zExit) + " mm). ";

    if (params.neutX_mm <= 0.0) {
        out.z_mm = std::clamp(zExit + 0.9 * (grid.Lz - zExit), zMin, zMax);
    } else if (params.neutX_mm < zMin || params.neutX_mm > zMax) {
        out.z_mm = std::clamp(params.neutX_mm, zMin, zMax);
        out.warning += "Neutralizer Z " + mm(params.neutX_mm) +
                       " mm is outside the downstream region [" + mm(zMin) +
                       ", " + mm(zMax) + "] mm; using " + mm(out.z_mm) + " mm. ";
    } else {
        out.z_mm = params.neutX_mm;
    }

    // Keep the injection disc inside the transverse domain.
    double rMax = 0.5 * std::min(grid.Lx, grid.Ly) - grid.dx;
    if (rMax <= 0.0) rMax = 0.5 * std::min(grid.Lx, grid.Ly);

    if (params.neutR_mm <= 0.0) {
        out.r_mm = rMax;
    } else if (params.neutR_mm > rMax) {
        out.r_mm = rMax;
        out.warning += "Neutralizer radius " + mm(params.neutR_mm) +
                       " mm exceeds the domain half-width; using " + mm(rMax) + " mm. ";
    } else {
        out.r_mm = params.neutR_mm;
    }
    return out;
}

void Simulator3D::updatePlumeModel(const SimParams& p) {
    grid_.plumeDensity = 0.0;
    // The particle neutralizer supplies the plume electrons itself; keeping
    // the Boltzmann fluid as well would neutralise the beam twice.
    if (!p.plumeElectrons || p.neutralizerOn() || p.grids.empty()) return;

    // Exit face of the last grid
    double z = p.firstGridZ_mm;
    for (size_t i = 0; i < p.grids.size(); i++) {
        z += p.grids[i].thickness_mm;
        if (i + 1 < p.grids.size()) z += p.grids[i].gap_mm;
    }
    grid_.plumeZStart_mm = z;
    grid_.plumeTe = p.plumeTe_eV;
    grid_.plumeV  = p.plumeV_V;

    if (p.plumeDensity > 0.0) { grid_.plumeDensity = p.plumeDensity; return; }

    if (p.plumeFloating) {
        // Global charge balance over the plume region (downstream of the
        // last grid): choose n_inf exp(-V_inf/Te) so the Boltzmann electron
        // charge there equals the ion charge there. Electrons then gather
        // where the potential is highest (inside the beam) and the plume
        // potential floats self-consistently; there is no feedback that
        // can drive it away.
        double Ni = 0.0;
        for (size_t i = 0; i < ions_.count; i++)
            if (ions_.alive[i] && ions_.z[i] >= z) Ni += ions_.weight[i];
        const int izP = static_cast<int>(std::ceil(z / grid_.dz));
        double vmax = -1e300;
        for (int iz = izP; iz < grid_.nz; iz++)
            for (int iy = 0; iy < grid_.ny; iy++)
                for (int ix = 0; ix < grid_.nx; ix++) {
                    size_t id = grid_.idx(ix, iy, iz);
                    if (!grid_.isBound[id]) vmax = std::max(vmax, grid_.V[id]);
                }
        if (Ni <= 0.0 || vmax < -1e299) { grid_.plumeDensity = 0.0; return; }
        const double cellVol = (grid_.dx * 1e-3) * (grid_.dy * 1e-3) * (grid_.dz * 1e-3);
        double S = 0.0;
        for (int iz = izP; iz < grid_.nz; iz++)
            for (int iy = 0; iy < grid_.ny; iy++)
                for (int ix = 0; ix < grid_.nx; ix++) {
                    size_t id = grid_.idx(ix, iy, iz);
                    if (grid_.isBound[id]) continue;
                    S += std::exp((grid_.V[id] - vmax) / p.plumeTe_eV) *
                         grid_.nodeVolumeFraction(ix, iy, iz) * cellVol;
                }
        grid_.plumeV = vmax;
        grid_.plumeDensity = (S > 0.0) ? Ni / S : 0.0;
        return;
    }

    // Automatic: mean ion density in the last 10% of the domain, so the
    // far plume is quasi-neutral on average across the cell.
    const double z0 = 0.9 * grid_.Lz;
    double w = 0.0;
    for (size_t i = 0; i < ions_.count; i++)
        if (ions_.alive[i] && ions_.z[i] >= z0) w += ions_.weight[i];
    const double vol = (grid_.Lx * 1e-3) * (grid_.Ly * 1e-3) * ((grid_.Lz - z0) * 1e-3);
    grid_.plumeDensity = (vol > 0.0) ? w / vol : 0.0;
}

void Simulator3D::reset() {
    iteration_ = 0;
    ionExitWeight_ = 0.0;
    neutCarry_ = 0.0;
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

    // Minimum potential on the aperture axis from the accel-grid mid-plane
    // to the downstream boundary: the electron-backstreaming barrier, which
    // usually sits slightly downstream of the accel grid.
    double g2Start = params.firstGridZ_mm + params.grids[0].thickness_mm + params.grids[0].gap_mm;
    double g2Center = g2Start + params.grids[1].thickness_mm / 2.0;

    int ix = grid_.nx / 2;
    int iy = grid_.ny / 2;
    int iz0 = std::clamp(static_cast<int>(g2Center / grid_.dz), 0, grid_.nz - 1);
    double vmin = grid_.V[grid_.idx(ix, iy, iz0)];
    for (int iz = iz0; iz < grid_.nz; iz++) vmin = std::min(vmin, grid_.V[grid_.idx(ix, iy, iz)]);
    return vmin;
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
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for
#else
    #pragma omp parallel for collapse(2)
#endif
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

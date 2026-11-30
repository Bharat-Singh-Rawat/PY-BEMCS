#include "core/ParticleManager.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

namespace BEMCS {

ParticleManager::ParticleManager()
    : rng_(std::random_device{}()),
      normal_(0.0, 1.0),
      uniform_(0.0, 1.0) {}

void ParticleManager::seed(unsigned s) {
    rng_.seed(s ? s : std::random_device{}());
    normal_.reset();
    uniform_.reset();
}

namespace {
// Normal velocity component of particles crossing a plane from a Maxwellian
// (flux-weighted half-Maxwellian): Rayleigh distributed, sigma*sqrt(-2 ln U).
template <class Rng, class Uni>
double fluxNormal(Rng& rng, Uni& uni, double sigma) {
    double u = std::max(uni(rng), 1e-300);
    return sigma * std::sqrt(-2.0 * std::log(u));
}
} // namespace

void ParticleManager::injectIons(ParticleArray& ions, const Grid3D& grid,
                                  const SimParams& params) {
    if (params.grids.empty()) return;

    double Te = params.electronTemp_eV;
    double v_bohm = std::sqrt(Q_E * Te / M_XE);
    // Stay one cell inside the aperture edge — scales with the grid.
    double rMax = std::max(params.grids[0].hole_radius_mm - grid.dx, 0.0);

    // Injection area: circular aperture (3D)
    double rMax_m = rMax * 1e-3;
    double injectionArea = PI * rMax_m * rMax_m;

    if (params.injectFullCrossSection)
        injectionArea = (grid.Lx * 1e-3) * (grid.Ly * 1e-3);
    if (params.injectBox)
        injectionArea = ((params.injectX1 - params.injectX0) * 1e-3) *
                        ((params.injectY1 - params.injectY0) * 1e-3);
    double I_ion = Q_E * 0.61 * params.plasmaDensity * v_bohm * injectionArea;
    double chargePerMacro = Q_E * params.macroWeight;
    double numInjectFloat = (I_ion * params.dt) / chargePerMacro;

    int numInject = static_cast<int>(numInjectFloat);
    if (uniform_(rng_) < (numInjectFloat - numInject)) numInject++;

    if (numInject <= 0) return;

    double v_spread = std::sqrt(Q_E * params.ionTemp_eV / M_XE);
    double cx = grid.Lx / 2.0;
    double cy = grid.Ly / 2.0;

    for (int i = 0; i < numInject; i++) {
        double px, py;
        if (params.injectBox) {
            px = params.injectX0 + (params.injectX1 - params.injectX0) * uniform_(rng_);
            py = params.injectY0 + (params.injectY1 - params.injectY0) * uniform_(rng_);
        } else if (params.injectFullCrossSection) {
            px = grid.Lx * uniform_(rng_);
            py = grid.Ly * uniform_(rng_);
        } else {
            // Uniform random position within circular aperture in X-Y plane
            double r = rMax * std::sqrt(uniform_(rng_));
            double theta = 2.0 * PI * uniform_(rng_);
            px = cx + r * std::cos(theta);
            py = cy + r * std::sin(theta);
        }
        // Place 2 cells in from z=0 so the particle is clearly inside the
        // domain and upstream of the first grid regardless of scaling.
        double pz = 2.0 * grid.dz;

        double pvx = normal_(rng_) * v_spread;
        double pvy = normal_(rng_) * v_spread;
        double pvz = v_bohm + normal_(rng_) * v_spread; // Z = beam direction

        ions.add(px, py, pz, pvx, pvy, pvz, Species::Ion, params.macroWeight);
    }
}

void ParticleManager::injectSourceElectrons(ParticleArray& electrons,
                                             const Grid3D& grid,
                                             const SimParams& params) {
    if (!params.rfEnable || params.grids.empty()) return;

    double Te = params.electronTemp_eV;
    // Per-component Maxwellian spread sqrt(kT/m) and mean speed
    // sqrt(8kT/(pi m)); one-sided random flux is n * vMean / 4.
    double sigma_e = std::sqrt(Q_E * Te / M_ELECTRON);
    double vMean_e = std::sqrt(8.0 * Q_E * Te / (PI * M_ELECTRON));
    double rMax = std::max(params.grids[0].hole_radius_mm - grid.dx, 0.0);
    double rMax_m = rMax * 1e-3;
    double injArea = PI * rMax_m * rMax_m;

    double I_e = Q_E * 0.25 * params.plasmaDensity * vMean_e * injArea;
    double chargePerMacro = Q_E * params.macroWeight;
    double numFloat = (I_e * params.dt) / chargePerMacro;

    int numInject = static_cast<int>(numFloat);
    if (uniform_(rng_) < (numFloat - numInject)) numInject++;

    if (numInject <= 0) return;

    double cx = grid.Lx / 2.0;
    double cy = grid.Ly / 2.0;

    for (int i = 0; i < numInject; i++) {
        double r = rMax * std::sqrt(uniform_(rng_));
        double theta = 2.0 * PI * uniform_(rng_);
        double px = cx + r * std::cos(theta);
        double py = cy + r * std::sin(theta);
        double pz = 2.0 * grid.dz; // Near upstream Z=0, scales with cell size

        double pvx = normal_(rng_) * sigma_e;
        double pvy = normal_(rng_) * sigma_e;
        double pvz = fluxNormal(rng_, uniform_, sigma_e); // into the domain

        electrons.add(px, py, pz, pvx, pvy, pvz, Species::Electron,
                      params.macroWeight);
    }
}

void ParticleManager::injectNeutralizerElectrons(ParticleArray& electrons,
                                                   const Grid3D& grid,
                                                   const SimParams& params,
                                                   const std::vector<Vec3>* sites) {
    int numInject = params.neutRate;
    if (numInject <= 0) return;

    double Te = params.neutElectronTemp;
    double v_e_th = std::sqrt(Q_E * Te / M_ELECTRON);  // per-component sigma
    double cx = grid.Lx / 2.0;
    double cy = grid.Ly / 2.0;
    double neutR = params.neutR_mm;
    const bool fromSites = sites && !sites->empty();

    for (int i = 0; i < numInject; i++) {
        double px, py, pz;
        if (fromSites) {
            const Vec3& q = (*sites)[std::min(sites->size() - 1,
                static_cast<size_t>(uniform_(rng_) * sites->size()))];
            px = std::clamp(q.x + (uniform_(rng_) - 0.5) * grid.dx, 0.0, grid.Lx);
            py = std::clamp(q.y + (uniform_(rng_) - 0.5) * grid.dy, 0.0, grid.Ly);
            pz = std::clamp(q.z + (uniform_(rng_) - 0.5) * grid.dz, 0.0, grid.Lz);
        } else {
            double r = neutR * std::sqrt(uniform_(rng_));
            double theta = 2.0 * PI * uniform_(rng_);
            px = cx + r * std::cos(theta);
            py = cy + r * std::sin(theta);
            pz = params.neutX_mm; // Neutralizer Z position along beam
        }

        double pvx = normal_(rng_) * v_e_th;
        double pvy = normal_(rng_) * v_e_th;
        double pvz = normal_(rng_) * v_e_th;

        electrons.add(px, py, pz, pvx, pvy, pvz, Species::Electron,
                      params.macroWeight);
    }
}

void ParticleManager::accumulateCharge(ParticleArray& particles, Grid3D& grid,
                                        double chargeSign,
                                        double macroWeight) const {
    // Each particle deposits its own weight (CEX splitting creates lighter
    // particles); macroWeight is kept in the signature for callers.
    (void)macroWeight;
    double cellVol = (grid.dx * 1e-3) * (grid.dy * 1e-3) * (grid.dz * 1e-3);
    const double perWeight = chargeSign * Q_E / cellVol;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(particles.count); i++) {
        if (!particles.alive[i]) continue;
        grid.accumulateCharge(particles.x[i], particles.y[i], particles.z[i],
                              perWeight * particles.weight[i]);
    }
}

ParticleManager::HitInfo
ParticleManager::removeDeadParticles(ParticleArray& particles,
                                      const Grid3D& grid,
                                      double mass, double dt, bool trackHits) {
    HitInfo info;
    const double Lx = grid.Lx, Ly = grid.Ly, Lz = grid.Lz;
    const double hStep = 0.5 * std::min({grid.dx, grid.dy, grid.dz});

    // Mirror a coordinate into [0, L] (specular reflection at both faces).
    auto fold = [](double& p, double L) -> bool {
        bool flipped = false;
        for (int k = 0; k < 4 && (p < 0.0 || p > L); k++) {
            p = (p < 0.0) ? -p : 2.0 * L - p;
            flipped = !flipped;
        }
        return flipped;
    };

    for (size_t i = 0; i < particles.count; i++) {
        if (!particles.alive[i]) continue;

        double px = particles.x[i], py = particles.y[i], pz = particles.z[i];
        if (std::isnan(px) || std::isnan(py) || std::isnan(pz)) {
            particles.alive[i] = 0;
            continue;
        }

        // Start of this step's straight path (positions in mm, v in m/s).
        const double sx = px - particles.vx[i] * dt * 1000.0;
        const double sy = py - particles.vy[i] * dt * 1000.0;
        const double sz = pz - particles.vz[i] * dt * 1000.0;
        const double len = std::sqrt((px - sx) * (px - sx) + (py - sy) * (py - sy) +
                                     (pz - sz) * (pz - sz));
        const int nSamp = std::max(1, static_cast<int>(std::ceil(len / hStep)));

        bool hit = false, lost = false;
        double hx = 0, hy = 0, hz = 0;
        bool flipX = false, flipY = false;   // mirror parity at the impact point
        for (int k = 1; k <= nSamp; k++) {
            const double t = static_cast<double>(k) / nSamp;
            double qx = sx + t * (px - sx), qy = sy + t * (py - sy), qz = sz + t * (pz - sz);
            if (qz < 0.0 || qz > Lz) { lost = true; break; }
            const bool fx = fold(qx, Lx), fy = fold(qy, Ly);
            if (grid.isInsideBoundary(qx, qy, qz)) {
                hit = true; hx = qx; hy = qy; hz = qz;
                flipX = fx; flipY = fy;
                break;
            }
        }

        if (!hit && !lost) {
            // Survived: apply the side-wall reflection to the end point.
            if (fold(px, Lx)) particles.vx[i] = -particles.vx[i];
            if (fold(py, Ly)) particles.vy[i] = -particles.vy[i];
            particles.x[i] = px; particles.y[i] = py;
            continue;
        }

        particles.alive[i] = 0;

        // Skip impacts on the z=0 plasma-source boundary (not a grid)
        if (trackHits && hit && hz > grid.dz) {
            const double v2 = particles.vx[i] * particles.vx[i] +
                              particles.vy[i] * particles.vy[i] +
                              particles.vz[i] * particles.vz[i];
            info.hitIndices.push_back(i);
            info.hitEnergies_eV.push_back(0.5 * mass * v2 / Q_E);
            info.hitIx.push_back(std::clamp(static_cast<int>(std::lround(hx / grid.dx)), 0, grid.nx - 1));
            info.hitIy.push_back(std::clamp(static_cast<int>(std::lround(hy / grid.dy)), 0, grid.ny - 1));
            info.hitIz.push_back(std::clamp(static_cast<int>(std::lround(hz / grid.dz)), 0, grid.nz - 1));
            info.hitVx.push_back(flipX ? -particles.vx[i] : particles.vx[i]);
            info.hitVy.push_back(flipY ? -particles.vy[i] : particles.vy[i]);
            info.hitVz.push_back(particles.vz[i]);
            info.hitSpecies.push_back(particles.species[i]);
            info.hitWeight.push_back(particles.weight[i]);
            info.hitOrigin.push_back(particles.origin[i]);
        }
    }

    particles.compact();
    return info;
}

} // namespace BEMCS

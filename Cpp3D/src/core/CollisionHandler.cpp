#include "core/CollisionHandler.h"
#include "core/SecondaryEmission.h"
#include "core/ParticleManager.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

namespace BEMCS {

CollisionHandler::CollisionHandler()
    : rng_(std::random_device{}()),
      normal_(0.0, 1.0),
      uniform_(0.0, 1.0) {}

void CollisionHandler::seed(unsigned s) {
    rng_.seed(s ? s : std::random_device{}() + 1u);
    normal_.reset();
    uniform_.reset();
}

double CollisionHandler::cexCrossSection(double E_eV) {
    const double E = std::max(E_eV, 1.0);       // fit is not meant below ~1 eV
    const double sigmaA2 = std::max(87.3 - 13.6 * std::log10(E), 0.0);
    return sigmaA2 * 1e-20;
}

void CollisionHandler::processCEX(ParticleArray& ions, const Grid3D& grid,
                                   const SimParams& params) {
    if (ions.count == 0) return;

    // Per-component spread of the thermal neutral velocity, sqrt(kT/m).
    double neutVth = std::sqrt(K_B * params.neutralTemp_K / M_XE);

    // Downstream face of the last grid: beyond it the downstream density
    double zLast = params.firstGridZ_mm;
    for (size_t k = 0; k < params.grids.size(); k++)
        zLast += params.grids[k].thickness_mm + (k + 1 < params.grids.size() ? params.grids[k].gap_mm : 0.0);
    const double nDown = params.neutralDensityDownstream >= 0.0 ? params.neutralDensityDownstream
                                                                : params.neutralDensity;

    // CEX splitting: each new slow ion becomes k ions of weight W/k with
    // independent thermal velocities (same charge, same expected erosion,
    // k times the samples of the CEX population).
    const int k = std::max(1, params.cexSplit);
    struct NewIon { double x, y, z, w; uint8_t org; };
    std::vector<NewIon> extra;

    const size_t n0 = ions.count;
    for (size_t i = 0; i < n0; i++) {
        if (!ions.alive[i]) continue;
        if (ions.species[i] == Species::CEX_Ion) continue;

        double pz = ions.z[i];
        // Only collide within grid region (beam along Z)
        if (pz < params.firstGridZ_mm || pz > grid.Lz) continue;

        double v2 = ions.vx[i] * ions.vx[i] + ions.vy[i] * ions.vy[i] +
                    ions.vz[i] * ions.vz[i];
        double g = std::max(std::sqrt(v2), 1.0);   // neutrals ~at rest

        // Cross-section at the *physical* ion energy: under dimensional
        // scaling the simulated energy is E/s. With n_n*s, v/sqrt(s) and
        // dt/sqrt(s), n*sigma*g*dt below is then scale-invariant.
        double E_phys = 0.5 * M_XE * v2 / Q_E * params.dimScaleFactor;
        double sigma = cexCrossSection(E_phys);

        const double nn = (pz > zLast) ? nDown : params.neutralDensity;
        double prob = 1.0 - std::exp(-nn * sigma * g * params.dt);

        if (uniform_(rng_) < prob) {
            // Replace velocity with thermal neutral velocity
            ions.vx[i] = normal_(rng_) * neutVth;
            ions.vy[i] = normal_(rng_) * neutVth;
            ions.vz[i] = normal_(rng_) * neutVth;
            ions.species[i] = Species::CEX_Ion;
            ions.origin[i] = (pz > zLast) ? 2 : 1;
            if (k > 1) {
                const double w = ions.weight[i] / k;
                ions.weight[i] = w;
                for (int j = 1; j < k; j++) extra.push_back({ions.x[i], ions.y[i], ions.z[i], w, ions.origin[i]});
            }
        }
    }
    for (const auto& e : extra)
        ions.add(e.x, e.y, e.z, normal_(rng_) * neutVth, normal_(rng_) * neutVth,
                 normal_(rng_) * neutVth, Species::CEX_Ion, e.w, e.org);
}

void CollisionHandler::emitElectrons(ParticleArray& electrons, int count, int ix, int iy,
                                     int iz, const Grid3D& grid, const SimParams& params,
                                     double weight) {
    if (count <= 0) return;
    // Outward surface normal at the impact node
    double n[3];
    if (!grid.surfaceNormal(ix, iy, iz, n)) { n[0] = 0; n[1] = 0; n[2] = -1; }   // buried
    const double nx = n[0], ny = n[1], nz = n[2];

    // Orthonormal basis (t1, t2, n)
    double ax = std::abs(nx) < 0.9 ? 1.0 : 0.0, ay = 1.0 - ax;
    double t1x = ay * nz, t1y = -ax * nz, t1z = ax * ny - ay * nx;
    double tl = std::sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
    t1x /= tl; t1y /= tl; t1z /= tl;
    const double t2x = ny * t1z - nz * t1y, t2y = nz * t1x - nx * t1z, t2z = nx * t1y - ny * t1x;

    const GridMaterial& mat = gridMaterial(params.gridMaterial);
    const double s = params.dimScaleFactor > 0 ? params.dimScaleFactor : 1.0;
    for (int k = 0; k < count; k++) {
        double v;
        if (params.seeModel == SimParams::SEEModel::Constant) {
            // Flux-weighted half-Maxwellian, T = 2 eV (original model)
            const double sigma = std::sqrt(Q_E * 2.0 / s / M_ELECTRON);
            const double vn = sigma * std::sqrt(-2.0 * std::log(std::max(uniform_(rng_), 1e-300)));
            const double v1 = normal_(rng_) * sigma, v2 = normal_(rng_) * sigma;
            electrons.add(ix * grid.dx + nx * grid.dx, iy * grid.dy + ny * grid.dy,
                          iz * grid.dz + nz * grid.dz,
                          vn * nx + v1 * t1x + v2 * t2x, vn * ny + v1 * t1y + v2 * t2y,
                          vn * nz + v1 * t1z + v2 * t2z, Species::Electron, weight);
            continue;
        }
        // Chung-Everhart energy (physical eV -> simulation units), cosine law
        const double E = SEE::chungEverhartEnergy(mat.workFunction_eV, 1.0 - uniform_(rng_)) / s;
        v = std::sqrt(2.0 * E * Q_E / M_ELECTRON);
        const double cosT = std::sqrt(uniform_(rng_)), sinT = std::sqrt(1.0 - cosT * cosT);
        const double ph = 2.0 * PI * uniform_(rng_);
        const double vn = v * cosT, v1 = v * sinT * std::cos(ph), v2 = v * sinT * std::sin(ph);
        // Start one cell out along the normal, in vacuum
        electrons.add(ix * grid.dx + nx * grid.dx, iy * grid.dy + ny * grid.dy,
                      iz * grid.dz + nz * grid.dz,
                      vn * nx + v1 * t1x + v2 * t2x, vn * ny + v1 * t1y + v2 * t2y,
                      vn * nz + v1 * t1z + v2 * t2z, Species::Electron, weight);
    }
}

int CollisionHandler::sampleCount(double yield) {
    // floor(yield) electrons plus one more with probability frac(yield)
    const int base = static_cast<int>(yield);
    return base + (uniform_(rng_) < yield - base ? 1 : 0);
}

void CollisionHandler::processSecondaryEmission(
    ParticleArray& electrons,
    const ParticleManager::HitInfo& ionHits,
    const ParticleManager::HitInfo& electronHits,
    const Grid3D& grid,
    const SimParams& params) {

    const GridMaterial& mat = gridMaterial(params.gridMaterial);
    const double s = params.dimScaleFactor > 0 ? params.dimScaleFactor : 1.0;

    // Ion-induced
    const double gammaP = SEE::ionPotential(IonGas::Xenon, mat);
    for (size_t h = 0; h < ionHits.hitIndices.size(); h++) {
        double gamma;
        if (params.seeModel == SimParams::SEEModel::Constant) {
            gamma = params.seeYield;
        } else {
            gamma = gammaP;
            if (params.seeKinetic) {
                const double Ephys = ionHits.hitEnergies_eV[h] * s;
                gamma += SEE::ionKinetic(std::sqrt(2.0 * Ephys * Q_E / M_XE));
            }
        }
        emitElectrons(electrons, sampleCount(gamma), ionHits.hitIx[h], ionHits.hitIy[h],
                      ionHits.hitIz[h], grid, params,
                      h < ionHits.hitWeight.size() ? ionHits.hitWeight[h] : params.macroWeight);
    }

    // Electron-induced (Vaughan)
    if (params.seeModel != SimParams::SEEModel::Analytic || !params.seeFromElectrons) return;
    for (size_t h = 0; h < electronHits.hitIndices.size(); h++) {
        const int ix = electronHits.hitIx[h], iy = electronHits.hitIy[h], iz = electronHits.hitIz[h];
        double theta = 0.0, n[3];
        if (h < electronHits.hitVx.size() && grid.surfaceNormal(ix, iy, iz, n)) {
            const double vx = electronHits.hitVx[h], vy = electronHits.hitVy[h], vz = electronHits.hitVz[h];
            const double v = std::sqrt(vx * vx + vy * vy + vz * vz);
            if (v > 0.0)
                theta = std::acos(std::clamp(-(vx * n[0] + vy * n[1] + vz * n[2]) / v, 0.0, 1.0));
        }
        const double delta = SEE::vaughan(electronHits.hitEnergies_eV[h] * s, theta, mat);
        emitElectrons(electrons, sampleCount(delta), ix, iy, iz, grid, params,
                      h < electronHits.hitWeight.size() ? electronHits.hitWeight[h] : params.macroWeight);
    }
}

} // namespace BEMCS

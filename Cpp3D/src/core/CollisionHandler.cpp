#include "core/CollisionHandler.h"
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

    for (size_t i = 0; i < ions.count; i++) {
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

        double prob = 1.0 - std::exp(-params.neutralDensity * sigma * g * params.dt);

        if (uniform_(rng_) < prob) {
            // Replace velocity with thermal neutral velocity
            ions.vx[i] = normal_(rng_) * neutVth;
            ions.vy[i] = normal_(rng_) * neutVth;
            ions.vz[i] = normal_(rng_) * neutVth;
            ions.species[i] = Species::CEX_Ion;
        }
    }
}

void CollisionHandler::processSecondaryEmission(
    ParticleArray& electrons,
    const ParticleManager::HitInfo& ionHits,
    const Grid3D& grid,
    const SimParams& params) {

    if (ionHits.hitIndices.empty()) return;

    double T_see = 2.0; // SEE electron temperature [eV]
    double sigma = std::sqrt(Q_E * T_see / M_ELECTRON);   // per-component

    for (size_t h = 0; h < ionHits.hitIndices.size(); h++) {
        if (uniform_(rng_) >= params.seeYield) continue;

        const int ix = ionHits.hitIx[h], iy = ionHits.hitIy[h], iz = ionHits.hitIz[h];

        // Outward surface normal: sum of directions to vacuum neighbours.
        double nx = 0, ny = 0, nz = 0;
        auto vac = [&](int jx, int jy, int jz) {
            if (jx < 0 || jy < 0 || jz < 0 || jx >= grid.nx || jy >= grid.ny || jz >= grid.nz)
                return false;
            return grid.isBound[grid.idx(jx, jy, jz)] == 0;
        };
        if (vac(ix + 1, iy, iz)) nx += 1;  if (vac(ix - 1, iy, iz)) nx -= 1;
        if (vac(ix, iy + 1, iz)) ny += 1;  if (vac(ix, iy - 1, iz)) ny -= 1;
        if (vac(ix, iy, iz + 1)) nz += 1;  if (vac(ix, iy, iz - 1)) nz -= 1;
        double nn = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nn == 0.0) { nz = -1.0; nn = 1.0; }   // buried cell: emit upstream
        nx /= nn; ny /= nn; nz /= nn;

        // Orthonormal basis (t1, t2, n).
        double ax = std::abs(nx) < 0.9 ? 1.0 : 0.0, ay = 1.0 - ax;
        double t1x = ay * nz, t1y = -ax * nz, t1z = ax * ny - ay * nx;
        double tl = std::sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
        t1x /= tl; t1y /= tl; t1z /= tl;
        double t2x = ny * t1z - nz * t1y, t2y = nz * t1x - nx * t1z, t2z = nx * t1y - ny * t1x;

        // Flux-weighted half-Maxwellian leaving the surface (cosine law).
        double vn = sigma * std::sqrt(-2.0 * std::log(std::max(uniform_(rng_), 1e-300)));
        double v1 = normal_(rng_) * sigma, v2 = normal_(rng_) * sigma;

        // Start one cell out along the normal, in vacuum.
        double px = ix * grid.dx + nx * grid.dx;
        double py = iy * grid.dy + ny * grid.dy;
        double pz = iz * grid.dz + nz * grid.dz;

        electrons.add(px, py, pz,
                      vn * nx + v1 * t1x + v2 * t2x,
                      vn * ny + v1 * t1y + v2 * t2y,
                      vn * nz + v1 * t1z + v2 * t2z,
                      Species::Electron, params.macroWeight);
    }
}

} // namespace BEMCS

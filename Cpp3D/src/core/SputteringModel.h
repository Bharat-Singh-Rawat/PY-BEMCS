#pragma once
#include "Grid3D.h"
#include "ParticleManager.h"
#include "Materials.h"

namespace BEMCS {

// ============================================================================
// Sputtering / Erosion Model
//
// Per ion impact: yield Y(E, theta) from the selected energy and angular
// models (see SimParams::sputterYield / sputterAngular and core/Materials.h
// for the sources), with theta between the ion velocity and the local
// surface normal. Accumulates the sputtered fraction of each cell's atoms
// and removes cells that exceed the failure threshold.
// ============================================================================
class SputteringModel {
public:
    // Returns true if any cells were removed (requires re-meshing)
    bool accumulateDamage(Grid3D& grid,
                          const ParticleManager::HitInfo& hits,
                          const SimParams& params);

    // ── Yield models. E is the *physical* ion energy [eV]. ─────────────
    // Yamamura-Tawara (1996) normal-incidence yield, any projectile/target.
    static double yieldYamamuraTawara(double E, const Projectile& ion, const GridMaterial& m);
    // Eckstein formula with the Yim (2017) xenon fit for this material.
    static double yieldEcksteinXe(double E, const GridMaterial& m);
    // Original empirical Xe-Mo fit.
    static double yieldLegacy(double E);
    // Threshold energy of the Yamamura-Tawara formula [eV]
    static double thresholdYamamuraTawara(const Projectile& ion, const GridMaterial& m);

    // Angular factor Y(theta)/Y(0), theta from the surface normal [rad].
    static double angularWei(double theta, const GridMaterial& m);
    static double angularYamamura(double theta, double f, double thetaOpt);

    // Selected model, xenon projectile (what the simulation uses).
    static double sputterYield(double E, double cosTheta, const SimParams& p);

    // Get current max damage value (for visualization)
    double maxDamage(const Grid3D& grid) const;
};

} // namespace BEMCS

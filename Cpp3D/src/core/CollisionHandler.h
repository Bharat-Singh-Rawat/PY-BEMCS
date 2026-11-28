#pragma once
#include "Particle.h"
#include "Grid3D.h"
#include "ParticleManager.h"
#include <random>

namespace BEMCS {

// ============================================================================
// Charge Exchange (CEX) and Secondary Electron Emission (SEE) handler
// ============================================================================
class CollisionHandler {
public:
    CollisionHandler();

    // Re-seed the RNG (0 = non-deterministic seed).
    void seed(unsigned s);

    // Xe+ + Xe resonant charge-exchange cross-section [m^2] at a lab-frame
    // ion energy E [eV] (Miller et al., J. Appl. Phys. 91, 984 (2002)):
    // sigma = (87.3 - 13.6 log10 E) A^2.
    static double cexCrossSection(double E_eV);

    // CEX collisions: primary ions → slow CEX ions
    void processCEX(ParticleArray& ions, const Grid3D& grid,
                    const SimParams& params);

    // Secondary electron emission from grid impacts
    void processSecondaryEmission(ParticleArray& electrons,
                                  const ParticleManager::HitInfo& ionHits,
                                  const Grid3D& grid,
                                  const SimParams& params);

private:
    std::mt19937 rng_;
    std::normal_distribution<double> normal_;
    std::uniform_real_distribution<double> uniform_;
};

} // namespace BEMCS

#pragma once
#include "Particle.h"
#include "Grid3D.h"
#include <random>

namespace BEMCS {

// ============================================================================
// Manages particle injection, boundary removal, charge accumulation
// ============================================================================
class ParticleManager {
public:
    ParticleManager();

    // Re-seed the RNG (0 = non-deterministic seed).
    void seed(unsigned s);

    // Inject beam ions from the plasma source (left boundary)
    void injectIons(ParticleArray& ions, const Grid3D& grid,
                    const SimParams& params);

    // Inject source electrons for RF co-extraction
    void injectSourceElectrons(ParticleArray& electrons, const Grid3D& grid,
                               const SimParams& params);

    // Inject params.neutRate neutralizer electrons. Positions: drawn from
    // `sites` (e.g. beam-ion positions) with a one-cell jitter when it is
    // non-empty, else uniform over a disc of radius params.neutR_mm on the
    // plane z = params.neutX_mm.
    void injectNeutralizerElectrons(ParticleArray& electrons, const Grid3D& grid,
                                     const SimParams& params,
                                     const std::vector<Vec3>* sites = nullptr);

    // Accumulate charge density on grid from particles
    void accumulateCharge(ParticleArray& particles, Grid3D& grid,
                          double chargeSign, double macroWeight) const;

    // Remove particles that hit boundaries or leave domain
    // Returns vectors of hit positions + energies for thermal/erosion
    struct HitInfo {
        std::vector<size_t> hitIndices;
        std::vector<double> hitEnergies_eV;
        std::vector<int> hitIx, hitIy, hitIz;  // Grid cell of impact
        // Velocity at impact [m/s], in the frame of the impact point (the
        // components are mirrored if the path crossed a symmetry wall)
        std::vector<double> hitVx, hitVy, hitVz;
        std::vector<Species> hitSpecies;
        std::vector<double> hitWeight;          // macro weight of the particle
        std::vector<uint8_t> hitOrigin;         // ParticleArray::origin
    };

    // Apply boundary conditions after a push and remove lost particles:
    //  - x/y faces: specular reflection (symmetry planes of the aperture array)
    //  - z faces: absorbed
    //  - electrodes: the step's straight path from (x - v dt) to x is sampled
    //    at <= dx/2 spacing, so fast particles cannot tunnel through thin
    //    grids. The first solid node along the path is the impact cell.
    // dt must be the step just used by the pusher [s].
    HitInfo removeDeadParticles(ParticleArray& particles, const Grid3D& grid,
                                 double mass, double dt, bool trackHits = true);

private:
    std::mt19937 rng_;
    std::normal_distribution<double> normal_;
    std::uniform_real_distribution<double> uniform_;
};

} // namespace BEMCS

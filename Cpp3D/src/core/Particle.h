#pragma once
#include "Vec3.h"
#include "Materials.h"
#include <vector>
#include <cstdint>

namespace BEMCS {

// ============================================================================
// Particle species enumeration
// ============================================================================
enum class Species : uint8_t {
    Ion         = 0,  // Primary beam ion
    CEX_Ion     = 1,  // Charge-exchange ion
    Electron    = 2,  // Plasma / SEE electron
    Neutral     = 3   // Background neutral (for DSMC if needed)
};

// ============================================================================
// Structure-of-Arrays (SoA) particle storage for cache-friendly access
// ============================================================================
struct ParticleArray {
    std::vector<double> x, y, z;       // Position [mm] (mesh coordinates)
    std::vector<double> vx, vy, vz;    // Velocity [m/s]
    std::vector<Species> species;       // Particle type
    std::vector<double>  weight;        // Macro-particle weight
    // Where the particle was created (diagnostics): 0 injected/primary,
    // 1 CEX upstream of the last grid's exit (gap, apertures), 2 CEX
    // downstream in the domain, 3 external source (e.g. far-plume CEX)
    std::vector<uint8_t> origin;
    std::vector<uint8_t> alive;         // Active flag (uint8_t, not vector<bool>: safe for parallel writes)
    size_t count = 0;                   // Number of active particles
    size_t capacity = 0;

    // Pre-allocate storage. Only grows the vectors' allocation; `capacity`
    // tracks the *size* of the vectors, which add() relies on for indexing.
    void reserve(size_t n) {
        x.reserve(n); y.reserve(n); z.reserve(n);
        vx.reserve(n); vy.reserve(n); vz.reserve(n);
        species.reserve(n); weight.reserve(n); alive.reserve(n); origin.reserve(n);
    }

    void resize(size_t n) {
        x.resize(n, 0.0); y.resize(n, 0.0); z.resize(n, 0.0);
        vx.resize(n, 0.0); vy.resize(n, 0.0); vz.resize(n, 0.0);
        species.resize(n, Species::Ion);
        weight.resize(n, 1.0);
        origin.resize(n, 0);
        alive.resize(n, 0);  // existing entries preserved, new slots dead
        capacity = n;
    }

    // Add a single particle, growing buffer if needed
    size_t add(double px, double py, double pz,
               double pvx, double pvy, double pvz,
               Species sp, double w, uint8_t org = 0) {
        if (count >= capacity) {
            size_t newCap = std::max(capacity * 2, (size_t)1024);
            resize(newCap);
        }
        size_t idx = count;
        x[idx] = px; y[idx] = py; z[idx] = pz;
        vx[idx] = pvx; vy[idx] = pvy; vz[idx] = pvz;
        species[idx] = sp;
        weight[idx] = w;
        origin[idx] = org;
        alive[idx] = 1;
        count++;
        return idx;
    }

    // Compact: remove dead particles by shifting alive ones forward
    void compact() {
        size_t writeIdx = 0;
        for (size_t i = 0; i < count; i++) {
            if (alive[i]) {
                if (writeIdx != i) {
                    x[writeIdx] = x[i]; y[writeIdx] = y[i]; z[writeIdx] = z[i];
                    vx[writeIdx] = vx[i]; vy[writeIdx] = vy[i]; vz[writeIdx] = vz[i];
                    species[writeIdx] = species[i];
                    weight[writeIdx] = weight[i];
                    origin[writeIdx] = origin[i];
                    alive[writeIdx] = 1;
                }
                writeIdx++;
            }
        }
        count = writeIdx;
    }

    void clear() {
        count = 0;
        // Don't deallocate, just reset count
    }
};

// ============================================================================
// Grid optic definition (maps from config.ini style)
// ============================================================================
struct GridOptic {
    double voltage_V    = 0.0;
    double thickness_mm = 1.0;
    double gap_mm       = 1.0;
    double hole_radius_mm = 1.0;
    double chamfer_deg  = 0.0;
};

// ============================================================================
// Simulation parameters (passed through the system)
// ============================================================================
struct SimParams {
    // Plasma
    double plasmaDensity    = 1e17;   // [m^-3]
    double electronTemp_eV  = 3.0;
    double ionTemp_eV       = 2.0;
    double neutralTemp_K    = 300.0;
    double neutralDensity   = 1e20;   // [m^-3]
    // Neutral density downstream of the last grid [m^-3]; < 0 = same as
    // neutralDensity. Neutrals escape through the grids, so the density
    // in the gap is typically ~10x the downstream value (NSTAR: ~9e18 in
    // the gap, ~7.5e17 just downstream; Goebel & Katz 2008, Wirz 2008).
    double neutralDensityDownstream = -1.0;
    // Split every new CEX ion into this many ions of 1/cexSplit the weight,
    // with independent thermal velocities. Charge and expected erosion are
    // unchanged; the CEX population (which drives accel-grid erosion) gets
    // cexSplit times more samples.
    int    cexSplit = 1;

    // Domain (mm)
    double Lx = 3.0, Ly = 3.0, Lz = 10.0;
    double dx = 0.05, dy = 0.05, dz = 0.05;
    // Z position [mm] of the first grid's upstream face (plasma-source gap)
    double firstGridZ_mm = 1.0;

    // Dimensional-scaling factor (1, 10, 100 from the UI combo). Set by
    // ControlPanel alongside the other scaled quantities. Physics models
    // (sputtering threshold, SEE yield, CEX cross-section) use this to
    // evaluate material parameters at the *physical* energy/velocity —
    // otherwise the scaled-down voltages never clear real thresholds.
    double dimScaleFactor = 1.0;

    // Acceleration / erosion
    double accelFactor      = 1.0;
    // A cell is removed once the sputtered atoms reach this fraction of the
    // atoms it contains (1.0 = the whole voxel has been sputtered away).
    // grid.damage stores the same dimensionless fraction.
    double cellFailThreshold = 1.0;

    // Grid material: sputter constants, atom density, electron emission
    // and thermal properties (core/Materials.h).
    GridMaterialId gridMaterial = GridMaterialId::Molybdenum;

    // Sputter yield vs energy at normal incidence:
    //  EcksteinFit    - Eckstein formula with the xenon fits of Yim (2017),
    //                   fitted to measured data down to ~15 eV (default)
    //  YamamuraTawara - analytic Yamamura-Tawara (1996), any ion/target
    //  Legacy         - 1.05e-4 (E - 30)^1.5, the original Xe-Mo fit
    enum class SputterYield { EcksteinFit, YamamuraTawara, Legacy };
    SputterYield sputterYield = SputterYield::EcksteinFit;
    // Incidence-angle dependence: Wei form with Yim (2017) xenon fits
    // (default), Yamamura with the 30 keV Xe-Mo fit, or none.
    enum class SputterAngular { Wei, Yamamura, None };
    SputterAngular sputterAngular = SputterAngular::Wei;
    double macroWeight      = 3e5;

    // RF co-extraction
    bool   rfEnable         = false;
    int    rfGridIndex      = 0;
    double rfFreqMHz        = 13.56;
    double rfAmplitudeV     = 500.0;

    // Neutralizer
    // Particle neutralizer: macro-electrons injected per step (0 = off).
    // When on, it replaces the Boltzmann plume fluid (plumeElectrons) so the
    // beam is not neutralised twice. See Simulator3D::resolveNeutralizer.
    int    neutRate         = 0;
    double neutElectronTemp = 2.0;   // [eV] neutralizer plume, ~1-3 eV (as plumeTe_eV)
    // Where neutralizer electrons are emitted (Simulator3D::step).
    // neutX_mm <= 0 (auto): along the beam, at the positions of beam ions
    // downstream of the last grid (the heavy macro-electrons are too slow
    // to spread from a single plane the way real electrons do in a few ns).
    // neutX_mm > 0: on that plane [mm], clamped into the region downstream
    // of the grids; neutR_mm <= 0 then emits at the transverse positions of
    // the beam ions near the plane, neutR_mm > 0 uniformly over a disc of
    // that radius [mm] (clamped to the domain half-width). Without beam
    // ions yet, emission falls back to the disc of the resolved radius.
    // resolveNeutralizer() reports the resolved plane/radius (auto plane:
    // 90% of the way from the last grid's exit face to the downstream face).
    double neutX_mm        = -1.0;
    double neutR_mm        = -1.0;
    // Current-balanced neutralizer: each step, inject as much electron
    // charge as the net ion charge that crossed the last grid's exit plane
    // in the previous step (a real neutralizer emits the extracted beam
    // current), instead of neutRate.
    bool   neutCurrentBalance = false;
    // The particle neutralizer is on with a fixed rate or current balance.
    // While it runs, the downstream boundary floats (Neumann, see
    // downstreamNeumann): a 0 V face would hold the plume ~accel-grid voltage
    // below it and the field would sweep every electron out of the domain.
    bool neutralizerOn() const { return neutCurrentBalance || neutRate > 0; }

    // Advanced
    double plasmaOffset_V  = 20.0;
    double dt              = 1e-9;   // Timestep [s]

    // Downstream (z = Lz) potential boundary. false: Dirichlet at
    // downstreamV_V (a neutralised plume at fixed potential). true: Neumann
    // (zero normal field). The x/y side faces are always symmetry planes
    // (Neumann for the field, specular reflection for particles), because the
    // domain models one aperture of a periodic grid array.
    bool   downstreamNeumann = false;
    double downstreamV_V     = 0.0;

    // Secondary electron emission (core/SecondaryEmission.h):
    //  Analytic - ion-induced: measured potential-emission yield of the
    //             material (Hagstrum 1956) or Baragiola's formula, plus
    //             optional kinetic emission; electron-induced: Vaughan model;
    //             emitted energies: Chung-Everhart
    //  Constant - fixed ion-induced yield seeYield, no electron-induced SEE
    enum class SEEModel { Analytic, Constant };
    SEEModel seeModel = SEEModel::Analytic;
    double seeYield        = 0.02;    // Constant model only
    // Ion kinetic emission gamma_k = a (v - v_th), a = 0.5e-5 s/m,
    // v_th = 3e4 m/s (heavy ions on metals, Assink 2026; no Xe-Mo data).
    // Off by default: CEX ions hitting the accel grid are below v_th.
    bool   seeKinetic       = false;
    bool   seeFromElectrons = true;   // Vaughan electron-induced SEE

    // Total hemispherical emissivity of the grid material (Mo ~0.1-0.3).
    double emissivity      = 0.2;

    // RNG seed for injection/collisions. 0 = non-deterministic.
    unsigned rngSeed       = 0;

    // Downstream (plume) Boltzmann electrons, n = n_inf exp((V - V_inf)/Te_inf),
    // applied downstream of the last grid's exit face. They neutralise the
    // beam the way the plume/neutraliser plasma does in a real thruster.
    // n_inf <= 0: set automatically every step to the mean beam-ion density
    // over the last 10% of the domain.
    bool   plumeElectrons     = true;
    double plumeTe_eV         = 2.0;
    double plumeV_V           = 0.0;
    double plumeDensity       = -1.0;   // [m^-3]; <= 0 = automatic
    // Floating plume (use with downstreamNeumann, where nothing pins the
    // plume potential): n_inf and V_inf are set every step by global charge
    // balance, total Boltzmann electron charge downstream of the last grid
    // = total ion charge there. The beam is fully compensated, as with a
    // neutraliser, and the plume potential floats self-consistently.
    bool   plumeFloating      = false;

    // Inject source ions over the whole upstream cross-section (the plasma
    // fills the discharge chamber; ions that hit the screen grid are lost)
    // instead of only inside the screen aperture.
    bool   injectFullCrossSection = false;
    // Emitter rectangle [mm, domain coordinates]: when set, ions are
    // injected uniformly over [injectX0,injectX1] x [injectY0,injectY1]
    // instead of the aperture disc or the full cross-section (e.g. an
    // emitter surface picked in the CAD import dialog).
    bool   injectBox = false;
    double injectX0 = 0.0, injectX1 = 0.0, injectY0 = 0.0, injectY1 = 0.0;

    // Simulation mode
    enum Mode { Both, Thermal, Erosion };
    Mode simMode = Both;

    // Grid optics
    std::vector<GridOptic> grids;

    // Magnetic field (uniform for now, can be extended to field map)
    Vec3 B_external = {0.0, 0.0, 0.0}; // [T]
};

} // namespace BEMCS

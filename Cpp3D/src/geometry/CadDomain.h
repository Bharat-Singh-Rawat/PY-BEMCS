#pragma once
#include "geometry/Mesh3D.h"
#include "core/Particle.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace BEMCS {

// ============================================================================
// CAD electrodes -> PIC domain
//
// Turns an imported surface mesh plus per-body voltages into what
// Simulator3D::buildDomainFromMasks needs: one voxel mask and voltage per
// electrode and the matching SimParams geometry (domain size, cell size,
// electrode stack in p.grids). Same recipe as examples/cad_beam_extraction:
//
//   - only bodies with a voltage are electrodes; other solids are skipped
//   - the beam runs along +z; if the emitter lies downstream of the
//     electrodes the geometry is mirrored in z so the plasma is upstream
//   - an emitter upstream of the first electrode sets where the plasma
//     starts, and ions are injected only over its x/y footprint
//   - electrodes are ordered along z; bodies whose z ranges overlap and
//     share a voltage are merged into one electrode
//   - the transverse domain is the electrodes' x/y bounding box (its side
//     walls act as symmetry planes); upstream_mm of plasma before the first
//     electrode and drift_mm after the last
// ============================================================================
struct CadDomainOptions {
    std::map<int, double> bodyVoltage;  // bodyId -> electrode voltage [V]
    // Optional emitter: bounding box [mm, CAD frame] of the bodies, faces or
    // edges picked as the particle source.
    bool hasEmitter = false;
    Vec3 emitLo, emitHi;
    double cellSize_mm = 0.0;           // <= 0: auto (~100 cells across the smallest extent)
    double upstream_mm = 1.0;
    double drift_mm = 5.0;
    long long maxCells = 10000000;
    // Transverse domain box [mm]. Default: the electrodes' x/y bounding box.
    // Set it to the section box when only a section was imported, so the
    // side walls sit exactly on the section's mirror planes.
    bool useBox = false;
    double boxX0 = 0, boxX1 = 0, boxY0 = 0, boxY1 = 0;
};

struct CadDomain {
    std::vector<std::vector<uint8_t>> masks;   // one per electrode, grid node order
    std::vector<double> voltages;              // one per electrode
    std::vector<std::vector<int>> bodies;      // CAD body ids in each electrode
    bool mirroredZ = false;
    bool emitterSetsUpstream = false;          // plasma starts at the emitter
    bool emitterLimitsInjection = false;       // injection box set from it
    int skippedBodies = 0;                     // solids without a voltage
};

// Fills `out` and the geometry fields of `p` (Lx, Ly, Lz, dx, dy, dz,
// firstGridZ_mm, grids, injectFullCrossSection); other fields of `p`
// (plasma, timestep, ...) are left as given. Returns false and sets `error`
// if the input can't be turned into a domain.
bool buildCadDomain(const SurfaceMesh& mesh, const CadDomainOptions& opt,
                    SimParams& p, CadDomain& out, std::string& error);

} // namespace BEMCS

#pragma once
#include "Vec3.h"
#include "Particle.h"
#include <vector>
#include <cstddef>
#include <algorithm>
#include <cassert>

namespace BEMCS {

// ============================================================================
// 3D Structured Grid for PIC fields
//
// Index convention: flat index = iz * (ny * nx) + iy * nx + ix
// All field arrays are stored flat for cache-friendly iteration.
// ============================================================================
class Grid3D {
public:
    int nx = 0, ny = 0, nz = 0;
    double dx = 0, dy = 0, dz = 0;  // Cell size [mm]
    double Lx = 0, Ly = 0, Lz = 0;  // Domain size [mm]

    // Potential boundary at z = Lz (see SimParams::downstreamNeumann).
    // x/y faces are always symmetry (Neumann) planes.
    bool   downstreamNeumann = false;
    double downstreamV = 0.0;

    // Plume electron model (see SimParams::plumeElectrons). Set by the
    // simulator each step; plumeDensity <= 0 disables it.
    double plumeZStart_mm = 1e30;
    double plumeDensity   = 0.0;   // [m^-3]
    double plumeTe        = 2.0;   // [eV]
    double plumeV         = 0.0;   // [V]
    size_t totalCells = 0;

    // Scalar fields
    std::vector<double> V;        // Electrostatic potential [V]
    std::vector<double> rho;      // Charge density [C/m³]
    std::vector<double> V_fixed;  // Fixed boundary potential
    std::vector<double> T_map;    // Temperature [K]
    std::vector<double> T_map_new;// Temperature buffer
    std::vector<double> damage;   // Sputtering damage accumulator

    // Vector electric field
    std::vector<double> Ex, Ey, Ez;

    // Vector magnetic field
    std::vector<double> Bx, By, Bz;

    // Boundary / geometry mask
    std::vector<uint8_t> isBound;    // 1 = solid boundary, 0 = vacuum
    std::vector<uint8_t> isInterior; // 1 = interior (solvable), 0 = boundary/edge

    // Grid mask per optic (for thermal tracking)
    std::vector<std::vector<uint8_t>> gridMasks;
    // Immutable snapshot of gridMasks taken at buildDomain; used for erosion diagnostics
    // so we can tell which voxels were original grid material even after cells are removed.
    std::vector<std::vector<uint8_t>> originalGridMasks;
    std::vector<double> gridTemps;

    void initialize(const SimParams& params);
    void buildDomain(const SimParams& params);
    void rebuildInteriorMask();   // lightweight: only recomputes isInterior after erosion
    void computeEField();

    // Node is a Dirichlet node: solid electrode / plasma boundary, or the
    // z = Lz plane when the downstream boundary is Dirichlet.
    inline bool isFixed(int iz, size_t id) const {
        return isBound[id] || (iz == nz - 1 && !downstreamNeumann);
    }

    // Fraction of a full cell volume owned by node (ix,iy,iz): 1/2 on each
    // symmetry/Neumann face it lies on. Used for charge density and to keep
    // the discrete Poisson operator symmetric.
    inline double nodeVolumeFraction(int ix, int iy, int iz) const {
        double w = 1.0;
        if (ix == 0 || ix == nx - 1) w *= 0.5;
        if (iy == 0 || iy == ny - 1) w *= 0.5;
        if (iz == 0 || iz == nz - 1) w *= 0.5;
        return w;
    }

    // Convert deposited charge (Q / full-cell volume) to a true density at
    // nodes on the domain faces, which own only part of a cell.
    void finalizeChargeDensity();
    void clearRho() { std::fill(rho.begin(), rho.end(), 0.0); }

    // Flat index from (ix, iy, iz)
    inline size_t idx(int ix, int iy, int iz) const {
        return static_cast<size_t>(iz) * ny * nx +
               static_cast<size_t>(iy) * nx + ix;
    }

    // Clamp grid indices
    inline int clampX(int ix) const { return std::clamp(ix, 0, nx - 1); }
    inline int clampY(int iy) const { return std::clamp(iy, 0, ny - 1); }
    inline int clampZ(int iz) const { return std::clamp(iz, 0, nz - 1); }

    // Trilinear interpolation of a scalar field at position (px, py, pz) in mm
    double interpolate(const std::vector<double>& field,
                       double px, double py, double pz) const;

    // Deposit charge [C / full-cell volume] with cloud-in-cell weights, the
    // same trilinear weights interpolate() uses (no self-force). Atomic-safe.
    void accumulateCharge(double px, double py, double pz, double chargeVal);

    // Check if position is inside a boundary cell
    bool isInsideBoundary(double px, double py, double pz) const;

    // Outward unit normal of the electrode surface at solid node (ix,iy,iz),
    // from the vacuum nodes within a radius of 3 cells (sum of the offset
    // vectors to them). Resolves inclined surfaces (aperture barrels,
    // chamfers, eroded grooves), not only the 6 axis directions. Returns
    // false for a node with no vacuum nearby (buried). Each vacuum offset is
    // weighted by 1/r so the nearest vacuum dominates.
    bool surfaceNormal(int ix, int iy, int iz, double n[3]) const;
};

} // namespace BEMCS

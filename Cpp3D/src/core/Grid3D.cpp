#include "core/Grid3D.h"
#include "core/Constants.h"
#include <cmath>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace BEMCS {

void Grid3D::initialize(const SimParams& params) {
    Lx = params.Lx; Ly = params.Ly; Lz = params.Lz;
    dx = params.dx; dy = params.dy; dz = params.dz;

    // Round, don't truncate: L/dx = 59.999999 must give 61 nodes, not 60.
    nx = static_cast<int>(std::lround(Lx / dx)) + 1;
    ny = static_cast<int>(std::lround(Ly / dy)) + 1;
    nz = static_cast<int>(std::lround(Lz / dz)) + 1;
    // Snap the domain to the node lattice so bounds checks match the grid.
    Lx = (nx - 1) * dx; Ly = (ny - 1) * dy; Lz = (nz - 1) * dz;
    // A particle neutralizer needs a floating plume (see SimParams).
    downstreamNeumann = params.downstreamNeumann || params.neutralizerOn();
    downstreamV = params.downstreamV_V;
    totalCells = static_cast<size_t>(nx) * ny * nz;

    V.assign(totalCells, 0.0);
    rho.assign(totalCells, 0.0);
    V_fixed.assign(totalCells, 0.0);
    T_map.assign(totalCells, 300.0);
    T_map_new.assign(totalCells, 300.0);
    damage.assign(totalCells, 0.0);

    Ex.assign(totalCells, 0.0);
    Ey.assign(totalCells, 0.0);
    Ez.assign(totalCells, 0.0);

    Bx.assign(totalCells, params.B_external.x);
    By.assign(totalCells, params.B_external.y);
    Bz.assign(totalCells, params.B_external.z);

    isBound.assign(totalCells, 0);
    isInterior.assign(totalCells, 0);

    gridMasks.clear();
    originalGridMasks.clear();
    gridTemps.clear();
}

void Grid3D::buildDomain(const SimParams& params) {
    initialize(params);

    // Build multi-grid optics geometry in 3D
    // The beam axis is along Z. Grids are planar structures with circular apertures.
    // In 3D: hole is a cylinder along Z through each grid slab.
    double currentZ = params.firstGridZ_mm; // Upstream face of the first grid [mm]

    for (size_t gi = 0; gi < params.grids.size(); gi++) {
        const auto& g = params.grids[gi];
        double gStart = currentZ;
        double gEnd   = gStart + g.thickness_mm;

        std::vector<uint8_t> mask(totalCells, 0);
#if defined(_MSC_VER) && !defined(__clang__)

        #pragma omp parallel for
#else

        #pragma omp parallel for collapse(3)
#endif
        for (int iz = 0; iz < nz; iz++) {
            for (int iy = 0; iy < ny; iy++) {
                for (int ix = 0; ix < nx; ix++) {
                    double px = ix * dx;
                    double py = iy * dy;
                    double pz = iz * dz;

                    // Check if within grid slab (along Z = beam axis)
                    if (pz >= gStart && pz <= gEnd) {
                        // Radial distance from beam axis (center of X-Y plane)
                        double cx = Lx / 2.0;
                        double cy = Ly / 2.0;
                        double r = std::sqrt((px - cx) * (px - cx) +
                                             (py - cy) * (py - cy));

                        // Aperture radius with chamfer
                        double localZ = pz - gStart;
                        double R_aperture = g.hole_radius_mm +
                            localZ * std::tan(g.chamfer_deg * PI / 180.0);

                        // Outside the hole = solid grid material
                        if (r >= R_aperture) {
                            size_t id = idx(ix, iy, iz);
                            isBound[id] = 1;
                            V_fixed[id] = g.voltage_V;
                            mask[id] = 1;
                        }
                    }
                }
            }
        }

        gridMasks.push_back(std::move(mask));
        gridTemps.push_back(300.0);
        currentZ = gEnd + g.gap_mm;
    }

    originalGridMasks = gridMasks;

    // Z=0 boundary (plasma source, upstream)
    double vPlasmaBound = params.grids.empty() ? 1000.0 + params.plasmaOffset_V
                          : params.grids[0].voltage_V + params.plasmaOffset_V;
    for (int iy = 0; iy < ny; iy++) {
        for (int ix = 0; ix < nx; ix++) {
            size_t id = idx(ix, iy, 0);
            isBound[id] = 1;
            V_fixed[id] = vPlasmaBound;
        }
    }

    // Downstream plane potential (used only when it is a Dirichlet boundary)
    if (!downstreamNeumann) {
        for (int iy = 0; iy < ny; iy++)
            for (int ix = 0; ix < nx; ix++)
                if (!isBound[idx(ix, iy, nz - 1)])
                    V_fixed[idx(ix, iy, nz - 1)] = downstreamV;
    }

    // Mark interior cells (not boundary, not domain edge)
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for
#else
    #pragma omp parallel for collapse(3)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                size_t id = idx(ix, iy, iz);
                if (!isBound[id] &&
                    ix > 0 && ix < nx - 1 &&
                    iy > 0 && iy < ny - 1 &&
                    iz > 0 && iz < nz - 1) {
                    isInterior[id] = 1;
                }
            }
        }
    }
}

void Grid3D::rebuildInteriorMask() {
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for
#else
    #pragma omp parallel for collapse(3)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                size_t id = idx(ix, iy, iz);
                isInterior[id] = (!isBound[id] &&
                                  ix > 0 && ix < nx - 1 &&
                                  iy > 0 && iy < ny - 1 &&
                                  iz > 0 && iz < nz - 1) ? 1 : 0;
            }
        }
    }
}

void Grid3D::computeEField() {
    const double dx_m = dx * 1e-3;
    const double dy_m = dy * 1e-3;
    const double dz_m = dz * 1e-3;

    // One component of -grad V along an axis at node (i) with neighbours
    // (im, ip). Rules:
    //  - symmetry face (x/y edges, or a Neumann z face): normal E = 0;
    //  - solid node next to vacuum: one-sided difference into the vacuum, so
    //    the surface node carries the full surface field (a central
    //    difference across the conductor surface would halve it);
    //  - otherwise: central difference.
    auto comp = [](double Vm, double V0, double Vp, bool solid,
                   bool mSolid, bool pSolid, double h) -> double {
        if (solid) {
            if (!pSolid && mSolid) return -(Vp - V0) / h;
            if (!mSolid && pSolid) return -(V0 - Vm) / h;
            if (mSolid && pSolid)  return 0.0;            // inside conductor
        }
        return -(Vp - Vm) / (2.0 * h);
    };
#if defined(_MSC_VER) && !defined(__clang__)

    #pragma omp parallel for
#else

    #pragma omp parallel for collapse(3)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                size_t id = idx(ix, iy, iz);
                bool solid = isBound[id] && iz > 0;   // z=0 plane is plasma, not metal

                // X (symmetry faces at ix = 0 and nx-1)
                if (ix == 0 || ix == nx - 1) {
                    Ex[id] = 0.0;
                } else {
                    size_t m = idx(ix - 1, iy, iz), p = idx(ix + 1, iy, iz);
                    Ex[id] = comp(V[m], V[id], V[p], solid, isBound[m], isBound[p], dx_m);
                }
                // Y
                if (iy == 0 || iy == ny - 1) {
                    Ey[id] = 0.0;
                } else {
                    size_t m = idx(ix, iy - 1, iz), p = idx(ix, iy + 1, iz);
                    Ey[id] = comp(V[m], V[id], V[p], solid, isBound[m], isBound[p], dy_m);
                }
                // Z: one-sided at z=0 (Dirichlet plasma face) and at a
                // Dirichlet z=Lz face; zero at a Neumann z=Lz face.
                if (iz == 0) {
                    Ez[id] = -(V[idx(ix, iy, 1)] - V[id]) / dz_m;
                } else if (iz == nz - 1) {
                    Ez[id] = downstreamNeumann ? 0.0
                           : -(V[id] - V[idx(ix, iy, iz - 1)]) / dz_m;
                } else {
                    size_t m = idx(ix, iy, iz - 1), p = idx(ix, iy, iz + 1);
                    Ez[id] = comp(V[m], V[id], V[p], solid,
                                  isBound[m] && iz - 1 > 0, isBound[p], dz_m);
                }
            }
        }
    }
}

double Grid3D::interpolate(const std::vector<double>& field,
                            double px, double py, double pz) const {
    double fx = px / dx;
    double fy = py / dy;
    double fz = pz / dz;

    int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 2);
    int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ny - 2);
    int iz0 = std::clamp(static_cast<int>(std::floor(fz)), 0, nz - 2);

    double wx = fx - ix0;
    double wy = fy - iy0;
    double wz = fz - iz0;

    double c000 = field[idx(ix0,     iy0,     iz0)];
    double c100 = field[idx(ix0 + 1, iy0,     iz0)];
    double c010 = field[idx(ix0,     iy0 + 1, iz0)];
    double c110 = field[idx(ix0 + 1, iy0 + 1, iz0)];
    double c001 = field[idx(ix0,     iy0,     iz0 + 1)];
    double c101 = field[idx(ix0 + 1, iy0,     iz0 + 1)];
    double c011 = field[idx(ix0,     iy0 + 1, iz0 + 1)];
    double c111 = field[idx(ix0 + 1, iy0 + 1, iz0 + 1)];

    double c00 = c000 * (1 - wx) + c100 * wx;
    double c01 = c001 * (1 - wx) + c101 * wx;
    double c10 = c010 * (1 - wx) + c110 * wx;
    double c11 = c011 * (1 - wx) + c111 * wx;

    double c0 = c00 * (1 - wy) + c10 * wy;
    double c1 = c01 * (1 - wy) + c11 * wy;

    return c0 * (1 - wz) + c1 * wz;
}

void Grid3D::accumulateCharge(double px, double py, double pz, double chargeVal) {
    double fx = px / dx, fy = py / dy, fz = pz / dz;
    int ix0 = std::clamp(static_cast<int>(std::floor(fx)), 0, nx - 2);
    int iy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ny - 2);
    int iz0 = std::clamp(static_cast<int>(std::floor(fz)), 0, nz - 2);
    double wx = std::clamp(fx - ix0, 0.0, 1.0);
    double wy = std::clamp(fy - iy0, 0.0, 1.0);
    double wz = std::clamp(fz - iz0, 0.0, 1.0);

    for (int c = 0; c < 8; c++) {
        int ox = c & 1, oy = (c >> 1) & 1, oz = (c >> 2) & 1;
        double w = (ox ? wx : 1.0 - wx) * (oy ? wy : 1.0 - wy) * (oz ? wz : 1.0 - wz);
        size_t id = idx(ix0 + ox, iy0 + oy, iz0 + oz);
        #pragma omp atomic
        rho[id] += chargeVal * w;
    }
}

void Grid3D::finalizeChargeDensity() {
#if defined(_MSC_VER) && !defined(__clang__)
    #pragma omp parallel for
#else
    #pragma omp parallel for collapse(2)
#endif
    for (int iz = 0; iz < nz; iz++) {
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                double w = nodeVolumeFraction(ix, iy, iz);
                if (w < 1.0) rho[idx(ix, iy, iz)] /= w;
            }
        }
    }
}

bool Grid3D::isInsideBoundary(double px, double py, double pz) const {
    int ix = std::clamp(static_cast<int>(std::round(px / dx)), 0, nx - 1);
    int iy = std::clamp(static_cast<int>(std::round(py / dy)), 0, ny - 1);
    int iz = std::clamp(static_cast<int>(std::round(pz / dz)), 0, nz - 1);
    return isBound[idx(ix, iy, iz)] != 0;
}

bool Grid3D::surfaceNormal(int ix, int iy, int iz, double n[3]) const {
    double sx = 0.0, sy = 0.0, sz = 0.0;
    constexpr int R = 3;
    for (int dz = -R; dz <= R; dz++)
        for (int dy = -R; dy <= R; dy++)
            for (int dx = -R; dx <= R; dx++) {
                const int r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0 || r2 > R * R) continue;       // sphere of radius R
                int jx = ix + dx, jy = iy + dy;
                const int jz = iz + dz;
                if (jz < 0 || jz >= nz) continue;
                // x/y walls are symmetry planes: mirror neighbours across them
                if (jx < 0) jx = -jx; else if (jx >= nx) jx = 2 * (nx - 1) - jx;
                if (jy < 0) jy = -jy; else if (jy >= ny) jy = 2 * (ny - 1) - jy;
                if (jx < 0 || jx >= nx || jy < 0 || jy >= ny) continue;
                if (isBound[idx(jx, jy, jz)]) continue;
                // Weight by 1/r so the nearest vacuum dominates
                const double w = 1.0 / std::sqrt(static_cast<double>(r2));
                sx += w * dx * this->dx; sy += w * dy * this->dy; sz += w * dz * this->dz;
            }
    const double len = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (len == 0.0) return false;
    n[0] = sx / len; n[1] = sy / len; n[2] = sz / len;
    return true;
}

} // namespace BEMCS
